from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import pyarrow as pa

from candidates import candidate_statistics
from data import DAY, HISTORY_START, HOUR, event_files

# входы модели в порядке обучения и прогноза
FEATURE_NAMES = (
    "pos",
    "recent_interest",
    "item_last_event_age",
    "views",
    "view_trend",
    "view_transition_share",
    "personal_score",
    "view_links",
    "views_7d",
    "personal_link_count",
    "favorite_age",
    "popular_rank",
    "best_source_rank",
    "view_link_strength",
    "views_after_favorite",
    "favorite_rank",
    "favorited",
    "location_contact_share",
    "view_rank",
    "viewers_7d",
    "segment_contacts_7d",
    "item_first_event_age",
    "contact_rate_7d",
    "favorites_1d",
    "favorite_rate_7d",
)

# возвращаем пропуск для нулевого знаменателя
def nonzero(column):
    return pl.when(pl.col(column) != 0).then(pl.col(column))


# число часов с последнего добавления кандидата в избранное покупателем до прогноза
def favorite_age(cutoff):
    return ((cutoff - pl.col('last_favorite')) / HOUR).alias('favorite_age')


# число часов с последнего наблюдаемого действия любого покупателя по кандидату до прогноза
def item_last_event_age(cutoff):
    return ((cutoff - pl.col('last_event')) / HOUR).alias('item_last_event_age')


# число часов с первого наблюдаемого действия любого покупателя по кандидату до прогноза
def item_first_event_age(cutoff):
    return ((cutoff - pl.col('first_event')) / HOUR).alias('item_first_event_age')


# доля первых контактов покупателя в локации кандидата среди всех его первых контактов в сегменте до прогноза
def location_contact_share():
    return (pl.when(pl.col('candidate_location').is_not_null()).then(pl.col('location_contacts') / nonzero('segment_contacts'))).alias('location_contact_share')


# отношение просмотров за сутки к среднесуточным просмотрам предыдущих шести дней со сглаживанием
def view_trend():
    # единица сглаживает редкие просмотры и защищает от деления на ноль
    return (pl.when(pl.col('has_history') == 1).then((pl.col('item_views_1d').cast(pl.Float64) + 1) / (pl.col('item_views_previous').cast(pl.Float64) / 6 + 1))).alias('view_trend')


# недельная доля зрителей написавших после просмотра со сглаживанием по сегменту
def contact_rate_7d():
    # средняя доля сегмента вносит вклад как двадцать дополнительных зрителей
    return (pl.when(pl.col('has_history') == 1).then((pl.col('contact_success') + 20 * pl.coalesce('segment_contact_rate','global_contact_rate')) / (pl.col('weekly_viewers') + 20))).alias('contact_rate_7d')


# недельная доля зрителей добавивших товар в избранное после просмотра со сглаживанием по сегменту
def favorite_rate_7d():
    # средняя доля сегмента вносит вклад как двадцать дополнительных зрителей
    return (pl.when(pl.col('has_history') == 1).then((pl.col('favorite_success') + 20 * pl.coalesce('segment_favorite_rate','global_favorite_rate')) / (pl.col('weekly_viewers') + 20))).alias('favorite_rate_7d')


# доля зрителей опорного объявления с переходом к просмотру кандидата среди всех зрителей опорного за прошлую историю
def view_transition_share():
    return (pl.col('view_transition_users') / nonzero('anchor_viewers')).alias('view_transition_share')


# число покупателей с переходом к просмотру кандидата деленное на корень из произведения чисел зрителей двух объявлений за прошлую историю
def view_link_strength():
    return (pl.col('view_transition_users') / (nonzero('anchor_viewers').cast(pl.Float64) * nonzero('candidate_viewers')).sqrt()).alias('view_link_strength')



# считаем просмотры кандидата и угасание интереса покупателя
def personal_view_aggregates(db, cutoff):
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE personal_views AS
        WITH candidate_pairs AS (
            SELECT DISTINCT requests.user_id,c.item_id FROM candidates c JOIN req requests USING(request_key)
        )
        SELECT h.user_id,h.item_id,
            -- считаем просмотры за семь суток до границы
            count(*) FILTER(WHERE h.event_time>={cutoff-7*DAY}) views_7d,
            count(*) FILTER(WHERE h.event_time>p.last_favorite) views_after_favorite,
            -- вес просмотра уменьшается вдвое за каждые сутки давности
            sum(power(2.0,-({cutoff}-h.event_time)/{DAY}::DOUBLE)) recent_interest
        FROM user_events h
        SEMI JOIN candidate_pairs USING(user_id,item_id)
        JOIN personal p USING(user_id,item_id)
        WHERE h.event_type=1 AND h.event_time<{cutoff}
        GROUP BY h.user_id,h.item_id
    """)


# собираем историю объявления и считаем зрителей за весь период переходов
def lifetime_item_aggregates(db, day):
    cutoff = day * DAY
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE item_lifetime AS
        WITH wanted AS (SELECT item_id FROM candidates UNION SELECT anchor FROM req)
        SELECT h.item_id,min(h.event_time) first_event,max(h.event_time) last_event,
            count(DISTINCT h.user_id) FILTER(WHERE h.event_type=1) lifetime_viewers
        FROM {event_files(HISTORY_START,day)} h SEMI JOIN wanted USING(item_id)
        ANTI JOIN contacts c ON h.event_type=3 AND h.user_id=c.user_id AND h.item_id=c.item_id AND h.event_time>c.event_time
        WHERE h.event_time<{cutoff}
        GROUP BY h.item_id
    """)


# считаем недельную активность и доли успехов по зрителям и объявлениям
def weekly_item_aggregates(db, day):
    cutoff = day * DAY
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE item_week AS
        WITH pairs AS (
            SELECT item_id,user_id,
                min(event_time) FILTER(WHERE event_type=1) first_view,max(event_time) FILTER(WHERE event_type=1) last_view,
                max(event_time) FILTER(WHERE event_type=2) last_favorite,
                count(*) FILTER(WHERE event_type=1 AND event_time>={cutoff-DAY}) views_1d,
                count(*) FILTER(WHERE event_type=1 AND event_time<{cutoff-DAY}) views_previous
            FROM {event_files(day-7,day)}
            WHERE event_type IN (1,2) AND event_time>={cutoff-7*DAY} AND event_time<{cutoff}
            GROUP BY item_id,user_id
        )
        SELECT p.item_id,
            count(last_view) viewers_7d,
            count(*) FILTER(WHERE last_favorite>={cutoff-DAY}) favorites_1d,
            sum(views_1d) views_1d,sum(views_previous) views_previous,
            count(*) FILTER(WHERE c.event_time>p.first_view) contacts_after_view,
            count(*) FILTER(WHERE p.last_favorite>p.first_view) favorites_after_view
        FROM pairs p LEFT JOIN contacts c ON p.user_id=c.user_id AND p.item_id=c.item_id
            AND c.event_time<{cutoff} AND c.event_time>={cutoff-7*DAY}
        GROUP BY p.item_id
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE segment_prior AS
        SELECT a.microcat_id,a.region_id,
            sum(w.contacts_after_view)/nullif(sum(w.viewers_7d),0) contact_rate,
            sum(w.favorites_after_view)/nullif(sum(w.viewers_7d),0) favorite_rate
        FROM item_week w JOIN active a USING(item_id) GROUP BY a.microcat_id,a.region_id
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE global_prior AS
        SELECT sum(contacts_after_view)/nullif(sum(viewers_7d),0) contact_rate,
            sum(favorites_after_view)/nullif(sum(viewers_7d),0) favorite_rate FROM item_week
    """)
# считаем первые контакты покупателя в сегменте и локации
def profile_aggregates(db, cutoff):
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE location_profiles AS
        SELECT requests.request_key,h.location_id,
            count(DISTINCT h.item_id) AS contacts,
            count(DISTINCT h.item_id) FILTER(WHERE h.event_time>={cutoff-7*DAY}) AS contacts_7d,
            grouping(h.location_id) AS is_segment
        FROM req requests JOIN user_events h
            ON requests.user_id=h.user_id AND requests.microcat_id=h.microcat_id AND requests.region_id=h.region_id
        WHERE h.event_type=3 AND h.event_time<{cutoff} GROUP BY GROUPING SETS ((requests.request_key,h.location_id),(requests.request_key))
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE segment_profiles AS
        SELECT request_key,contacts AS segment_contacts,contacts_7d AS segment_contacts_7d
        FROM location_profiles WHERE is_segment=1
    """)


# собираем все признаки одной таблицей в порядке входов модели
def aggregate_features(db, day):
    cutoff = day * DAY
    personal_view_aggregates(db, cutoff)
    lifetime_item_aggregates(db, day)
    weekly_item_aggregates(db, day)
    profile_aggregates(db, cutoff)
    candidate_statistics(db)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE raw_features AS
        SELECT requests.request_key,c.item_id,
          -- место кандидата в объединенной выдаче до сортировки моделью
          c.pos AS pos,
          -- число просмотров кандидата покупателем за всю историю до прогноза
          coalesce(p.views,0) AS views,
          -- признак добавления кандидата в избранное этим покупателем до прогноза
          (p.last_favorite IS NOT NULL)::INTEGER AS favorited,
          -- число разных покупателей просмотревших кандидата за последние семь суток
          CASE WHEN i.item_id IS NOT NULL THEN coalesce(w.viewers_7d,0) END AS viewers_7d,
          -- признак наличия хотя бы одного события по кандидату до прогноза
          (i.item_id IS NOT NULL)::INTEGER AS has_history,
          -- учитываем связи попавшие в список соседей по просмотрам
          coalesce(co.view_links,0) AS view_links,
          -- от каждого из пяти недавних объявлений берем лучший вклад
          coalesce(co.personal_score,0) AS personal_score,
          -- место кандидата по давности избранного покупателя до прогноза
          source_stats.favorite_rank AS favorite_rank,
          -- место кандидата по давности просмотров покупателя до прогноза
          source_stats.view_rank AS view_rank,
          -- место кандидата по числу отправителей первых сообщений в сегменте за семь суток
          source_stats.popular_rank AS popular_rank,
          -- число просмотров кандидата покупателем за последние семь суток
          coalesce(pv.views_7d,0) AS views_7d,
          -- число просмотров кандидата строго после последнего добавления покупателем в избранное и до прогноза
          CASE WHEN p.last_favorite IS NOT NULL THEN coalesce(pv.views_after_favorite,0) END AS views_after_favorite,
          -- вес просмотра уменьшается вдвое за каждые сутки давности
          coalesce(pv.recent_interest,0) AS recent_interest,
          -- число объявлений сегмента по которым покупатель впервые написал за последние семь суток
          coalesce(prof.segment_contacts_7d,0) AS segment_contacts_7d,
          -- число разных покупателей добавивших кандидата в избранное за последние сутки
          CASE WHEN i.item_id IS NOT NULL THEN coalesce(w.favorites_1d,0) END AS favorites_1d,
          -- считаем объявления среди пяти последних разных просмотров без опорного
          coalesce(co.personal_link_count,0) AS personal_link_count,
          -- лучшее место кандидата среди всех предложивших его источников в данном запросе
          source_stats.best_source_rank AS best_source_rank,
          p.last_favorite,i.last_event,i.first_event,
          candidate.location_id AS candidate_location,prof.segment_contacts,coalesce(loc.contacts,0) AS location_contacts,
          coalesce(w.views_1d,0) AS item_views_1d,coalesce(w.views_previous,0) AS item_views_previous,
          coalesce(w.contacts_after_view,0) AS contact_success,coalesce(w.favorites_after_view,0) AS favorite_success,
          coalesce(w.viewers_7d,0) AS weekly_viewers,prior.contact_rate AS segment_contact_rate,
          overall.contact_rate AS global_contact_rate,prior.favorite_rate AS segment_favorite_rate,
          overall.favorite_rate AS global_favorite_rate,coalesce(transition_stats.view_users,0) AS view_transition_users,
          a.lifetime_viewers AS anchor_viewers,i.lifetime_viewers AS candidate_viewers
        FROM candidates c JOIN req requests USING(request_key) JOIN active candidate USING(item_id)
        LEFT JOIN personal p ON p.user_id=requests.user_id AND p.item_id=c.item_id
        LEFT JOIN personal_views pv ON pv.user_id=requests.user_id AND pv.item_id=c.item_id
        LEFT JOIN item_lifetime i ON i.item_id=c.item_id
        LEFT JOIN item_lifetime a ON a.item_id=requests.anchor
        LEFT JOIN item_week w ON w.item_id=c.item_id
        LEFT JOIN segment_prior prior ON prior.microcat_id=requests.microcat_id AND prior.region_id=requests.region_id
        LEFT JOIN segment_profiles prof USING(request_key)
        LEFT JOIN location_profiles loc ON loc.request_key=requests.request_key AND loc.location_id=candidate.location_id AND loc.is_segment=0
        LEFT JOIN source_features source_stats USING(request_key,item_id)
        LEFT JOIN cooccurrence co USING(request_key,item_id)
        LEFT JOIN all_transitions transition_stats USING(request_key,item_id)
        CROSS JOIN global_prior overall
    """)


# собираем итоговые признаки пакетами без загрузки всей таблицы в память
def feature_table(db, day):
    aggregate_features(db,day)
    with TemporaryDirectory() as folder:
        # читаем по сто тысяч строк за раз для ограничения памяти
        rows = db.sql("SELECT * FROM raw_features").to_arrow_reader(100_000)
        frames = iter(rows)
        first = next(frames,None)
        if first is None:
            empty_columns = [pa.array([],type=field.type) for field in rows.schema]
            first = pa.RecordBatch.from_arrays(empty_columns,schema=rows.schema)

        for index,batch in enumerate(chain((first,),frames)):
            frame = pl.from_arrow(batch).with_columns(
                favorite_age(day*DAY), location_contact_share(),
                item_last_event_age(day*DAY), item_first_event_age(day*DAY), view_trend(),
                contact_rate_7d(), favorite_rate_7d(), view_transition_share(), view_link_strength(),
            )
            frame.select("request_key","item_id",*FEATURE_NAMES).write_parquet(Path(folder)/f"{index}.parquet")
        db.execute(f"CREATE OR REPLACE TEMP TABLE features AS SELECT * FROM read_parquet('{Path(folder).as_posix()}/*.parquet')")
    db.execute("DROP TABLE raw_features")


# готовим кандидатов для одного временного среза
def build_candidates(db, day, edges):
    from candidates import fill_lists, neighbor_lists, ordered_lists, personal_lists, popular_lists, prepare_seeds
    from data import user_history

    user_history(db,day)
    personal_lists(db)
    # популярность считаем по первым сообщениям за семь суток
    popular_lists(db,day*DAY,7*DAY)
    prepare_seeds(db)
    neighbor_lists(db,edges,day*DAY)
    ordered_lists(db)
    fill_lists(db,"candidates")


# сохраняем общую таблицу признаков и независимые цели среза
def build_fold(db, day, sample, edges):
    from time import perf_counter
    import data

    started = perf_counter()
    folder = data.WORK / f"fold_{day}_{sample}_{Path(edges.split(chr(39))[1]).parent.name}"
    marker = folder / "ready"
    files = ("features","requests","targets","population")
    if marker.exists() and all((folder/f"{name}.parquet").is_file() for name in files):
        columns = db.execute(f"DESCRIBE SELECT * FROM '{(folder/'features.parquet').as_posix()}'").fetchall()
        if tuple(row[0] for row in columns)==("fold_day","user_id","request_key","item_id",*FEATURE_NAMES,"label"):
            return folder, perf_counter()-started
    folder.mkdir(exist_ok=True)
    data.requests_and_targets(db,day,sample)
    build_candidates(db,day,edges)
    feature_table(db,day)
    assert db.execute("SELECT count(*)=(SELECT count(*) FROM candidates) AND count(*)=count(DISTINCT (request_key,item_id)) FROM features").fetchone()[0]
    statements = {
        "features":f"""SELECT {day} AS fold_day,requests.user_id,f.*,(event_time.item_id IS NOT NULL)::INTEGER AS label
                FROM features f JOIN req requests USING(request_key) LEFT JOIN targets event_time USING(request_key,item_id) ORDER BY f.request_key,f.pos""",
        "requests":"SELECT all_req.request_key,coalesce(req.target_n,0) AS target_n FROM all_req LEFT JOIN req USING(request_key)",
        "targets":"SELECT * FROM targets ORDER BY request_key,item_id",
        "population":f"""WITH counts AS (SELECT user_id,count(*) AS n FROM req GROUP BY user_id)
                SELECT {day} AS fold_day,a.user_id,count(*) AS requests_before,
                    hash(a.user_id,{data.SEED})%{sample}=0 AS selected,coalesce(max(counts.n),0) AS with_targets
                FROM anchors a LEFT JOIN counts USING(user_id) GROUP BY a.user_id""",
    }
    for name,query in statements.items():
        db.execute(f"COPY ({query}) TO '{(folder/f'{name}.parquet').as_posix()}' (FORMAT PARQUET)")
    marker.touch()
    return folder, perf_counter()-started

