import hashlib

import data
from data import requests_and_targets, user_history, user_partitions

# максимум кандидатов на запрос перед ранжированием
LIMIT = 100
# максимум соседей на опорное объявление для каждого типа перехода
NEIGHBORS = 100
# резерв мест для кандидатов из просмотров и избранного покупателя
PERSONAL_LIMIT = 20
# добавка к рангу в знаменателе которая смягчает разницу между соседними позициями
RRF_OFFSET = 60
# максимальный интервал между событиями одного перехода в микросекундах
HALF_HOUR = 1_800_000_000


# строим списки просмотров и избранного покупателя
def personal_lists(db):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE personal AS
        SELECT user_id,item_id,
            count(*) FILTER (WHERE event_type=1) views,
            max(event_time) FILTER (WHERE event_type=1) last_view,max(event_time) FILTER (WHERE event_type=2) last_favorite
        FROM user_events GROUP BY user_id,item_id
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE personal_rank AS
        WITH lists AS (
            SELECT requests.request_key,p.item_id,p.last_view,p.last_favorite
            FROM req requests JOIN personal p USING(user_id) JOIN active c USING(item_id)
            ANTI JOIN blocked b ON b.user_id=requests.user_id AND b.item_id=p.item_id
            WHERE c.microcat_id=requests.microcat_id AND c.region_id=requests.region_id AND p.item_id<>requests.anchor
        ),
        expanded AS (
            SELECT request_key,item_id,1 source,last_favorite last_time FROM lists WHERE last_favorite IS NOT NULL
            UNION ALL
            SELECT request_key,item_id,2,last_view FROM lists WHERE last_view IS NOT NULL
        )
        SELECT request_key,item_id,source,row_number() OVER(PARTITION BY request_key,source ORDER BY last_time DESC,item_id) pos
        FROM expanded QUALIFY pos<={LIMIT}
    """)


# считаем популярность и сохраняем запас для исключения контактов
def popular_lists(db, cutoff, week):
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE week_messages AS
        SELECT c.item_id,microcat_id,region_id,location_id,count(*) senders
        FROM contacts JOIN active c USING(item_id)
        WHERE event_time>={cutoff-week} AND event_time<{cutoff}
        GROUP BY c.item_id,microcat_id,region_id,location_id
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE source_caps AS
        WITH per_request AS (
            SELECT requests.request_key,count(*) blocked_n
            FROM req requests JOIN blocked b USING(user_id) JOIN active c ON c.item_id=b.item_id
            WHERE requests.microcat_id=c.microcat_id AND requests.region_id=c.region_id GROUP BY requests.request_key
        )
        SELECT microcat_id,region_id,{LIMIT+1}+coalesce(max(blocked_n),0) cap
        FROM req LEFT JOIN per_request USING(request_key) GROUP BY microcat_id,region_id
    """)
    db.execute("CREATE OR REPLACE TEMP TABLE popular_rank (request_key BIGINT,item_id INTEGER,source INTEGER,pos BIGINT)")
    for local in (False,True):
        keys = "microcat_id,region_id,location_id" if local else "microcat_id,region_id"
        source = 7 if local else 3
        db.execute(f"""
            INSERT INTO popular_rank
            WITH top AS (
                SELECT item_id,microcat_id,region_id,location_id,senders FROM week_messages JOIN source_caps USING(microcat_id,region_id)
                QUALIFY row_number() OVER(PARTITION BY {keys} ORDER BY senders DESC,item_id)<=cap
            )
            SELECT requests.request_key,top.item_id,{source},
                row_number() OVER (PARTITION BY request_key ORDER BY senders DESC,top.item_id) pos
            FROM req requests JOIN top USING({keys})
            ANTI JOIN blocked b ON b.user_id=requests.user_id AND b.item_id=top.item_id
            WHERE top.item_id<>requests.anchor QUALIFY pos<={LIMIT}
        """)


# выбираем опорное объявление и недавние разные просмотры покупателя
def prepare_seeds(db):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE seeds AS
        WITH recent AS (
            SELECT requests.request_key,p.item_id,row_number() OVER(PARTITION BY request_key ORDER BY last_view DESC,p.item_id) seed_rank
            FROM req requests JOIN personal p USING(user_id) JOIN active c USING(item_id)
            WHERE p.last_view IS NOT NULL AND p.item_id<>requests.anchor AND c.microcat_id=requests.microcat_id AND c.region_id=requests.region_id
            -- персональные переходы строим по пяти последним разным просмотренным объявлениям
            QUALIFY seed_rank<=5
        )
        SELECT request_key,anchor item_id,0 seed_rank FROM req
        UNION ALL SELECT * FROM recent
    """)


# сохраняем первый переход покупателя между объявлениями
def build_transition_file(db, path, history, roots, cutoff):
    # сохраняем только первый момент перехода пользователя для переиспользования срезов
    db.execute(f"""
        COPY (
            WITH ordered AS (
                SELECT user_id,item_id,event_time,event_type,microcat_id,region_id,

                    list(event_time) OVER (PARTITION BY user_id ORDER BY event_time,item_id,event_type,microcat_id,region_id,location_id
                        -- для переходов рассматриваем не больше десяти следующих действий покупателя
                        ROWS BETWEEN 1 FOLLOWING AND 10 FOLLOWING) next_times
                FROM {history} WHERE event_time<{cutoff}
            ),
            starts AS (
                SELECT user_id,item_id,microcat_id,region_id,event_time,unnest(list_distinct(next_times)) end_at
                FROM ordered SEMI JOIN {roots} USING(item_id)
                WHERE event_type=1 AND microcat_id IS NOT NULL AND region_id IS NOT NULL
            ),
            ends AS (
                SELECT h.user_id,h.item_id,h.event_time,h.event_type,h.microcat_id,h.region_id FROM {history} h
                LEFT JOIN contacts c USING(user_id,item_id)
                WHERE h.event_time<{cutoff} AND (h.event_type=1 OR (h.event_type=3 AND h.event_time=c.event_time))
            )
            SELECT s.item_id origin,d.item_id destination,s.user_id,d.event_type kind,min(d.event_time) first_at
            FROM starts s JOIN ends d ON d.user_id=s.user_id AND d.event_time=s.end_at AND d.microcat_id=s.microcat_id AND d.region_id=s.region_id
            WHERE s.item_id<>d.item_id AND d.event_time>s.event_time AND d.event_time-s.event_time<={HALF_HOUR}
            GROUP BY s.item_id,d.item_id,s.user_id,d.event_type
        ) TO '{path.as_posix()}' (FORMAT PARQUET)
    """)


# ранжируем соседей и собираем персональные вклады
def neighbor_lists(db, transitions, cutoff):
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE edge_totals AS
        SELECT edges.origin,edges.destination,edges.kind,count(*) AS users
        FROM {transitions} AS edges
        SEMI JOIN (SELECT DISTINCT item_id FROM seeds) AS roots ON roots.item_id=edges.origin
        WHERE edges.first_at<{cutoff}
        GROUP BY edges.origin,edges.destination,edges.kind
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE origin_segments AS
        SELECT totals.*,source.microcat_id,source.region_id
        FROM edge_totals AS totals
        JOIN active AS source ON source.item_id=totals.origin
    """)
    db.execute("DROP TABLE edge_totals")
    db.execute("""
        CREATE OR REPLACE TEMP TABLE neighbor_counts AS
        SELECT links.origin,links.destination,links.kind,links.users
        FROM origin_segments AS links
        JOIN active AS destination ON destination.item_id=links.destination
            AND destination.microcat_id=links.microcat_id AND destination.region_id=links.region_id
    """)
    db.execute("DROP TABLE origin_segments")
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE neighbors AS
        SELECT *,row_number() OVER (PARTITION BY origin,kind ORDER BY users DESC,destination) neighbor_pos
        FROM neighbor_counts QUALIFY neighbor_pos<={NEIGHBORS}
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE neighbor_signals AS
        WITH signals AS (
            SELECT requests.request_key,n.destination item_id,n.kind,n.users,s.seed_rank,n.neighbor_pos,
                row_number() OVER(PARTITION BY requests.request_key,n.destination,s.seed_rank
                    ORDER BY n.neighbor_pos,n.kind) best_kind
            FROM seeds s JOIN neighbors n ON n.origin=s.item_id JOIN req requests USING(request_key)
            ANTI JOIN blocked b ON b.user_id=requests.user_id AND b.item_id=n.destination
            WHERE n.destination<>requests.anchor
        )
        SELECT request_key,item_id,kind,
            coalesce(max(users) FILTER(WHERE seed_rank=0),0) anchor_users,
            coalesce(sum(1.0/(seed_rank*neighbor_pos)) FILTER(WHERE seed_rank>0 AND best_kind=1),0) personal_score,
            count(*) FILTER(WHERE seed_rank>0 AND best_kind=1) personal_link_count
        FROM signals GROUP BY request_key,item_id,kind
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE neighbor_rank AS
        SELECT request_key,item_id,CASE WHEN kind=1 THEN 4 ELSE 5 END source,
            row_number() OVER(PARTITION BY request_key,kind ORDER BY anchor_users DESC,item_id) pos
        FROM neighbor_signals WHERE anchor_users>0 QUALIFY pos<={LIMIT}
        UNION ALL
        SELECT request_key,item_id,6,row_number() OVER(PARTITION BY request_key ORDER BY round(sum(personal_score),12) DESC,item_id) pos
        FROM neighbor_signals WHERE personal_score>0 GROUP BY request_key,item_id QUALIFY pos<={LIMIT}
    """)


# объединяем источники и сохраняем приоритет личных кандидатов
def ordered_lists(db):
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE preliminary AS
        WITH ranks AS (
            SELECT * FROM personal_rank UNION ALL
            SELECT * FROM popular_rank UNION ALL SELECT * FROM neighbor_rank
        ),
        aggregated AS (
            SELECT request_key,item_id,min(source*{LIMIT}+pos) FILTER(WHERE source<=2) personal_pos,
                sum(1.0/({RRF_OFFSET}+pos)) fusion,
                min(source) source, min(pos) FILTER (WHERE source=7) local_pos,
                min(pos) FILTER (WHERE source=3) popular_pos
            FROM ranks GROUP BY request_key,item_id
        ),
        personal_order AS (
            SELECT *,row_number() OVER(PARTITION BY request_key ORDER BY personal_pos NULLS LAST,item_id) personal_rank
            FROM aggregated
        ),
        availability AS (SELECT request_key,countif(source NOT IN (3,7)) other_sources FROM ranks GROUP BY request_key)
        SELECT a.request_key,item_id,row_number() OVER(PARTITION BY a.request_key ORDER BY
            CASE WHEN personal_pos IS NOT NULL AND personal_rank<={PERSONAL_LIMIT} THEN personal_rank END NULLS LAST,
            CASE WHEN other_sources=0 THEN coalesce(local_pos, {LIMIT}+popular_pos) END NULLS LAST,
            fusion DESC,item_id) pos
        FROM personal_order a JOIN availability USING(request_key) QUALIFY pos<={LIMIT}
    """)


# дополняем короткий список разрешенными объявлениями каталога
def fill_lists(db, output):
    max_cap = db.execute("SELECT max(cap) FROM source_caps").fetchone()[0]
    max_cap = LIMIT + 1 if max_cap is None else max_cap
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE {output} AS
        WITH short AS (
            SELECT requests.* FROM req requests LEFT JOIN (SELECT request_key,count(*) n FROM preliminary GROUP BY request_key) p USING(request_key)
            WHERE coalesce(n,0)<{LIMIT}
        ),
        pool AS (
            SELECT c.microcat_id,c.region_id,c.location_id,min(item_id,{max_cap}) items FROM active c
            SEMI JOIN (SELECT DISTINCT microcat_id,region_id FROM short) s USING(microcat_id,region_id) GROUP BY c.microcat_id,c.region_id,c.location_id
        ),
        segment AS (
            SELECT microcat_id,region_id,min(item_id,{max_cap}) items FROM pool,unnest(items) u(item_id) GROUP BY microcat_id,region_id
        ),
        locations AS (
            SELECT microcat_id,region_id,location_id,unnest(items) item_id FROM pool
            SEMI JOIN (SELECT DISTINCT microcat_id,region_id,location_id FROM short) s USING(microcat_id,region_id,location_id)
        ),
        full_pool AS (
            SELECT microcat_id,region_id,NULL::INTEGER location_id,unnest(items) item_id FROM segment
            UNION ALL SELECT * FROM locations
        ),
        spare AS (
            SELECT requests.request_key,p.item_id,min(CASE WHEN p.location_id=requests.location_id THEN 0 ELSE 1 END) priority
            FROM short requests JOIN full_pool p ON p.microcat_id=requests.microcat_id AND p.region_id=requests.region_id AND (p.location_id=requests.location_id OR p.location_id IS NULL)
            ANTI JOIN blocked b ON b.user_id=requests.user_id AND b.item_id=p.item_id
            WHERE p.item_id<>requests.anchor GROUP BY requests.request_key,p.item_id
        ),
        combined AS (
            SELECT request_key,item_id,pos priority FROM preliminary
            UNION ALL
            SELECT request_key,item_id,{LIMIT}+row_number() OVER(PARTITION BY request_key ORDER BY priority,item_id) FROM spare
        ),
        best AS (SELECT request_key,item_id,min(priority) priority FROM combined GROUP BY request_key,item_id)
        SELECT request_key,item_id,row_number() OVER (PARTITION BY request_key ORDER BY priority,item_id) pos
        FROM best QUALIFY pos<={LIMIT}
    """)


# собираем исходные объявления и считаем переходы по частям истории
def transitions_for_days(db, days, train_sample, valid_sample, train_days):
    user_partitions(db)
    signature = f"{train_sample}_{valid_sample}_{tuple(days)}_{tuple(train_days)}_{LIMIT}_{NEIGHBORS}_{HALF_HOUR}"
    identity = hashlib.sha256(signature.encode()).hexdigest()[:12]
    folder = data.WORK / f"roots_{identity}"
    folder.mkdir(exist_ok=True)
    for day in days:
        path = folder / f"{day}.parquet"
        if path.exists():
            continue
        requests_and_targets(db, day, train_sample if day in train_days else valid_sample)
        user_history(db, day)
        personal_lists(db)
        prepare_seeds(db)
        db.execute(f"COPY (SELECT DISTINCT item_id FROM seeds) TO '{path.as_posix()}' (FORMAT PARQUET)")
        print(f"Исходные объявления для среза {day}",flush=True)
    paths = ",".join(f"'{(folder / f'{day}.parquet').as_posix()}'" for day in days)
    db.execute(f"CREATE OR REPLACE TEMP TABLE roots AS SELECT DISTINCT item_id FROM read_parquet([{paths}])")
    print(f"Объявлений для расчёта связей: {db.execute('SELECT count(*) FROM roots').fetchone()[0]:,}",flush=True)
    folder = data.WORK / f"edges_{identity}"
    folder.mkdir(exist_ok=True)
    # число частей соответствует разбиению истории по хешу покупателя
    for bucket in range(32):
        path = folder / f"{bucket}.parquet"
        if path.exists():
            continue
        history = f"read_parquet('{(data.WORK / 'user_days').as_posix()}/user_bucket={bucket}/*.parquet')"
        build_transition_file(db,path,history,"roots",0)
        if (bucket+1)%4==0:
            print(f"Связи: {bucket+1}/32",flush=True)
    return f"read_parquet('{folder.as_posix()}/*.parquet')"


# собираем позиции источников и статистики переходов для найденных кандидатов
def candidate_statistics(db):
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE source_features AS
        WITH source_rows AS (
            SELECT * FROM personal_rank UNION ALL SELECT * FROM popular_rank
            UNION ALL SELECT * FROM neighbor_rank
        ),
        sources AS (
            SELECT request_key,item_id,source,min(source_rows.pos) pos
            FROM source_rows SEMI JOIN candidates USING(request_key,item_id)
            GROUP BY request_key,item_id,source
        )
            SELECT request_key,item_id,min(pos) best_source_rank,
              min(pos) FILTER(WHERE source=1) favorite_rank,min(pos) FILTER(WHERE source=2) view_rank,
              min(pos) FILTER(WHERE source=3) popular_rank
            FROM sources GROUP BY request_key,item_id

    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE cooccurrence AS
            SELECT request_key,item_id,max(anchor_users) FILTER(WHERE kind=1) view_links,
                sum(personal_score) personal_score,
                sum(personal_link_count) personal_link_count
            FROM neighbor_signals GROUP BY request_key,item_id

    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE all_transitions AS
            SELECT c.request_key,c.item_id,max(n.users) view_users
            FROM candidates c JOIN req requests USING(request_key)
            JOIN neighbor_counts n ON n.origin=requests.anchor AND n.destination=c.item_id AND n.kind=1
            GROUP BY c.request_key,c.item_id

    """)
