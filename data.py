import atexit
import csv
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path

import duckdb
import pandas as pd

# число микросекунд в сутках
DAY = 86_400_000_000
# число микросекунд в часе
HOUR = DAY // 24
# общий сид для отбора покупателей по хешу и обучения модели
SEED = 20261216
# первый доступный день истории относительно нулевого момента прогноза
HISTORY_START = -28
# временный каталог одного запуска
WORK: Path | None = None
# шесть дней для обучения первой модели
TRAIN_DAYS = (-10,-9,-8,-7,-6,-5)
# три дня для расчёта общей метрики валидации
VALID_DAYS = (-4,-3,-2)
# последний размеченный день для отдельной контрольной оценки
CONTROL_DAY = -1
# нулевой остаток от деления хеша выбирает примерно половину покупателей
TRAIN_DIVISOR = 2
# нулевой остаток от деления хеша выбирает примерно восьмую часть покупателей
VALID_DIVISOR = 8


# открываем базу с ограничением памяти и местом для временных файлов
def connect(database=":memory:"):
    db = duckdb.connect(database)
    # четыре потока и ограничение памяти для подготовки данных в дакдб
    db.execute("SET threads=4; SET memory_limit='3800MB'; SET preserve_insertion_order=false")
    db.execute("SET temp_directory=?", [str(WORK / "spill")])
    db.execute("SET enable_progress_bar=false")
    return db


# проверяем схемы файлов и наличие сегментов у опорных объявлений
def check_inputs(db):
    expected = {
        "catalog": {"item_id", "microcat_id", "region_id", "location_id"},
        "history": {"user_id", "item_id", "event_type", "event_time_offset_us",
                    "microcat_id", "region_id", "location_id"},
        "requests": {"request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"},
    }
    for table, columns in expected.items():
        db.execute(f"CREATE VIEW {table} AS SELECT * FROM '{table}.parquet'")
        schema = db.execute(f"DESCRIBE {table}").fetchall()
        if not columns <= {row[0] for row in schema}:
            raise ValueError(f"Invalid schema for {table}")
        count = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        print(f"{table}: {count:,}", flush=True)
    total, unique, missing = db.execute("""
        SELECT count(*),count(DISTINCT request_id),countif(c.region_id IS NULL OR c.microcat_id IS NULL)
        FROM requests requests LEFT JOIN catalog c ON c.item_id=requests.anchor_item_id
    """).fetchone()
    if total != unique or missing:
        raise ValueError("Duplicate requests or missing anchor segments")
    if not db.execute("SELECT count(*)=count(DISTINCT item_id) FROM catalog").fetchone()[0]:
        raise ValueError("Catalog item IDs must be unique")
    bounds = db.execute("SELECT min(anchor_view_offset_us),max(anchor_view_offset_us) FROM requests").fetchone()
    # опорные просмотры относятся к шести часам перед моментом прогноза
    if bounds[0] < -6*HOUR or bounds[1] >= 0:
        raise ValueError(f"Unexpected request offsets: {bounds}")


# собираем путь к разделам истории за нужные сутки
def event_files(first, stop):
    paths = ",".join(f"'{(WORK / 'days' / f'{day}.parquet').as_posix()}'" for day in range(first,stop))
    return f"read_parquet([{paths}])"


# удаляем полные дубли и сохраняем первые сообщения покупателей
def prepare(db):
    ready = WORK / "prepared"
    if ready.exists():
        return
    print("Подготовка событий", flush=True)
    db.execute(f"""
        COPY (
            SELECT user_id,item_id,event_time_offset_us event_time,
                -- внутренние коды просмотров избранного и первых сообщений
                CASE event_type WHEN 'view' THEN 1 WHEN 'favorite' THEN 2
                    WHEN 'first_text_message' THEN 3 ELSE error('Unknown event type') END::UTINYINT event_type,
                microcat_id microcat_id,region_id region_id,location_id location_id,
                floor(event_time_offset_us/{DAY})::INTEGER day_index
            FROM history
        ) TO '{WORK.as_posix()}/raw_days' (FORMAT PARQUET, PARTITION_BY (day_index), OVERWRITE_OR_IGNORE)
    """)
    clean = WORK / "days"
    clean.mkdir(exist_ok=True)
    for day_dir in sorted((WORK / "raw_days").iterdir()):
        day = int(day_dir.name.split("=")[1])
        target_file = clean / f"{day}.parquet"
        db.execute(f"""
            COPY (SELECT DISTINCT user_id,item_id,event_time,event_type,microcat_id,region_id,location_id
                  FROM read_parquet('{day_dir.as_posix()}/*.parquet',hive_partitioning=false))
            TO '{target_file.as_posix()}' (FORMAT PARQUET)
        """)
    if list(sorted(int(file.stem) for file in clean.glob("*.parquet"))) != list(range(HISTORY_START,0)):
        raise ValueError("Unexpected history day range")
    db.execute(f"""
        COPY (SELECT user_id,item_id,min(event_time) event_time FROM {event_files(HISTORY_START,0)} WHERE event_type=3 GROUP BY user_id,item_id)
        TO '{(WORK / 'contacts.parquet').as_posix()}' (FORMAT PARQUET)
    """)
    ready.touch()


# проверяем границы и покрытие секунд во всех окнах разметки
def check_windows(db):
    coverage = db.execute(f"""
        WITH seconds AS (
            SELECT DISTINCT floor(event_time/1000000)::BIGINT AS s FROM {event_files(TRAIN_DAYS[0],0)}
        ), gaps AS (
            SELECT s,s-lag(s) OVER(ORDER BY s) AS gap FROM seconds
        )
        SELECT floor(s/86400)::INTEGER AS day,min(s) AS first_second,max(s) AS last_second,
            86400-count(*) AS empty_seconds,max(gap) AS max_gap_seconds
        FROM gaps GROUP BY day ORDER BY day
    """).df()
    if coverage.day.tolist() != list(range(TRAIN_DAYS[0],0)):
        raise ValueError("Отсутствуют календарные дни в окнах разметки")
    if not ((coverage.first_second==coverage.day*86_400)
            & (coverage.last_second==(coverage.day+1)*86_400-1)).all():
        raise ValueError("События не покрывают обе границы одного из окон разметки")
    return coverage


# восстанавливаем последний известный каталог по событиям до границы
def snapshot(db, day):
    if day == 0:
        db.execute("""
            CREATE OR REPLACE TEMP VIEW active AS
            SELECT item_id,microcat_id microcat_id,region_id region_id,location_id location_id FROM catalog
            WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
        """)
        return
    filename = WORK / f"snapshot_{day}.parquet"
    previous = WORK / f"snapshot_{day-1}.parquet"
    if not filename.exists():
        first = day-1 if previous.exists() else HISTORY_START
        updates = f"""
            SELECT item_id,arg_max(struct_pack(microcat_id:=microcat_id,region_id:=region_id,location_id:=location_id),struct_pack(event_time:=event_time,microcat_id:=microcat_id,region_id:=region_id,location_id:=location_id)) state
            FROM {event_files(first,day)} GROUP BY item_id
        """
        if previous.exists():
            updates = f"""
                WITH updates AS ({updates})
                SELECT * FROM updates UNION ALL
                SELECT p.* FROM '{previous.as_posix()}' p ANTI JOIN updates USING(item_id)
            """
        db.execute(f"COPY ({updates}) TO '{filename.as_posix()}' (FORMAT PARQUET)")
    db.execute(f"""
        CREATE OR REPLACE TEMP VIEW active AS
        SELECT item_id,state.microcat_id microcat_id,state.region_id region_id,state.location_id location_id FROM '{filename.as_posix()}'
        WHERE state.microcat_id IS NOT NULL AND state.region_id IS NOT NULL
    """)


# строим запросы и независимо находим все их допустимые цели
def requests_and_targets(db, day, sample_divisor):
    cutoff = day*DAY
    snapshot(db, day)
    if day == 0:
        db.execute("""
            CREATE OR REPLACE TEMP TABLE req AS
            SELECT file_row_number request_key,request_id,user_id,anchor_item_id anchor,
                anchor_view_offset_us anchor_time,c.microcat_id,c.region_id,c.location_id
            FROM read_parquet('requests.parquet',file_row_number=true) requests
            LEFT JOIN active c ON c.item_id=requests.anchor_item_id
        """)
        return None

    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE anchors AS
        SELECT user_id,active.microcat_id,active.region_id,first(h.item_id ORDER BY event_time DESC,h.item_id) anchor,max(event_time) anchor_time
        FROM {event_files(day-1,day)} h JOIN active USING(item_id)
        -- берём просмотры за шесть часов до границы
        WHERE h.event_type=1 AND h.event_time>={cutoff-6*HOUR} AND h.event_time<{cutoff}
        GROUP BY user_id,active.microcat_id,active.region_id;
        CREATE OR REPLACE TEMP TABLE all_req AS
        SELECT row_number() OVER (ORDER BY user_id,a.microcat_id,a.region_id) request_key,user_id,anchor,anchor_time,a.microcat_id,a.region_id,c.location_id
        FROM anchors a JOIN active c ON c.item_id=a.anchor
        WHERE hash(user_id,{SEED})%{sample_divisor}=0
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE targets AS
        SELECT requests.request_key,c.item_id FROM contacts event_time JOIN active c USING(item_id)
        JOIN all_req requests ON requests.user_id=event_time.user_id AND requests.microcat_id=c.microcat_id AND requests.region_id=c.region_id
        -- цели находятся в следующих сутках после границы
        WHERE event_time.event_time>={cutoff} AND event_time.event_time<{cutoff+DAY} AND c.item_id<>requests.anchor
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE req AS
        WITH totals AS (SELECT request_key,count(*) target_n FROM targets GROUP BY request_key)
        SELECT * FROM all_req JOIN totals USING(request_key)
    """)


# выбираем прошлые события и контакты покупателей из выбранных запросов
def user_history(db, day):
    cutoff = day*DAY
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE blocked AS
        SELECT user_id,item_id FROM contacts SEMI JOIN (SELECT DISTINCT user_id FROM req) u USING(user_id)
        WHERE event_time<{cutoff}
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE user_events AS
        SELECT h.* FROM {event_files(HISTORY_START,day)} h
        SEMI JOIN (SELECT DISTINCT user_id FROM req) u USING(user_id)
        ANTI JOIN contacts c ON h.event_type=3 AND h.user_id=c.user_id AND h.item_id=c.item_id AND h.event_time>c.event_time
        WHERE h.event_time<{cutoff}
    """)


# раскладываем события по непересекающимся группам покупателей
def user_partitions(db):
    ready = WORK / "user_ready"
    if ready.exists():
        return
    db.execute(f"""
        COPY (
            -- тридцать две части истории позволяют считать переходы пакетами
            SELECT h.*,hash(h.user_id)%32 user_bucket FROM {event_files(HISTORY_START,0)} h
            ANTI JOIN contacts c ON h.event_type=3 AND h.user_id=c.user_id AND h.item_id=c.item_id AND h.event_time>c.event_time
        ) TO '{(WORK / 'user_days').as_posix()}' (FORMAT PARQUET, PARTITION_BY (user_bucket), OVERWRITE_OR_IGNORE)
    """)
    ready.touch()


# используем временный каталог текущего запуска
def configure(directory=None):
    global WORK
    if directory is None:
        workspace = TemporaryDirectory(prefix="i2i-")
        atexit.register(workspace.cleanup)
        directory = workspace.name
    WORK = Path(directory)
    return WORK


# считаем полноту порядок и предел точности найденных кандидатов
def metrics(db, table):
    return db.execute(f"""
        WITH hits AS (
            SELECT p.request_key,count(event_time.item_id) hits,
                sum(1/log2(p.pos+1)) FILTER(WHERE event_time.item_id IS NOT NULL AND p.pos<=10) dcg
            FROM {table} p LEFT JOIN targets event_time USING(request_key,item_id) GROUP BY p.request_key
        ),
        ideal AS (
            SELECT n,sum(1/log2(i+1)) idcg FROM range(1,11) n(n)
            JOIN range(1,11) p(i) ON i<=n GROUP BY n
        )
        SELECT count(*),avg(coalesce(hits,0)/target_n),avg(coalesce(dcg,0)/ideal.idcg),avg(coalesce(oracle.idcg,0)/ideal.idcg)
        FROM req requests JOIN ideal ON n=least(target_n,10) LEFT JOIN hits USING(request_key)
        LEFT JOIN ideal oracle ON oracle.n=least(coalesce(hits.hits,0),10)
    """).fetchall()[0]


# проверяем итоговый файл по запросам каталогу и контактам
def verify_csv(db, path, predicted=None):
    with path.open(encoding="utf-8",newline="") as file:
        reader = csv.reader(file)
        if next(reader,None) != ["request_id","item_ids"]:
            raise ValueError("Неверный заголовок CSV")
        rows = list(reader)
    if any(len(row)!=2 for row in rows):
        raise ValueError("Ожидались два поля в каждой строке CSV")
    if predicted is not None and rows != [list(row) for row in predicted]:
        raise ValueError("CSV отличается от отсортированных прогнозов")
    original = db.execute("SELECT request_key,request_id FROM req ORDER BY request_key").fetchall()
    ids = [row[0] for row in rows]
    if len(ids)!=len(set(ids)) or [row[1] for row in original] != ids:
        raise ValueError("Повторы или несовпадение идентификаторов и порядка запросов")
    entries = []
    for (request_key,_),(_,items) in zip(original,rows):
        item_ids = [int(item) for item in items.split(" ")] if items else []
        if items != " ".join(map(str,item_ids)) or len(item_ids)>10 or len(set(item_ids))!=len(item_ids):
            raise ValueError("Повтор объявления или неверная длина списка")
        entries.extend((request_key,item_id) for item_id in item_ids)
    db.execute("CREATE OR REPLACE TEMP TABLE submitted (request_key BIGINT,item_id INTEGER)")
    db.register("csv_rows",pd.DataFrame(entries,columns=["request_key","item_id"]))
    db.execute("INSERT INTO submitted SELECT * FROM csv_rows").fetchall()
    db.unregister("csv_rows")
    invalid = db.execute("""
        SELECT count(*) FROM submitted s JOIN req requests USING(request_key)
        LEFT JOIN active a USING(item_id) LEFT JOIN blocked b ON requests.user_id=b.user_id AND s.item_id=b.item_id
        WHERE a.item_id IS NULL OR a.microcat_id IS DISTINCT FROM requests.microcat_id OR a.region_id IS DISTINCT FROM requests.region_id
        OR requests.anchor=s.item_id OR b.item_id IS NOT NULL
    """).fetchone()[0]
    lengths = db.execute("""
        WITH segments AS (SELECT microcat_id,region_id,count(*) n FROM active GROUP BY microcat_id,region_id),
        contacts_in_segment AS (
            SELECT requests.request_key,count(*) n FROM req requests JOIN blocked b USING(user_id)
            JOIN active c ON c.item_id=b.item_id
            WHERE requests.microcat_id=c.microcat_id AND requests.region_id=c.region_id AND b.item_id<>requests.anchor GROUP BY requests.request_key
        ),
        lengths AS (SELECT request_key,count(*) n FROM submitted GROUP BY request_key),
        totals AS (
            SELECT requests.request_id,coalesce(g.n,0) AS segment_size,
                CASE WHEN a.microcat_id=requests.microcat_id AND a.region_id=requests.region_id THEN 1 ELSE 0 END
                    +coalesce(c.n,0) AS excluded,
                coalesce(l.n,0) AS actual,requests.request_key
            FROM req requests LEFT JOIN segments g USING(microcat_id,region_id)
            LEFT JOIN active a ON a.item_id=requests.anchor
            LEFT JOIN contacts_in_segment c USING(request_key) LEFT JOIN lengths l USING(request_key)
        )
        SELECT request_id,segment_size,excluded,actual,least(10,segment_size-excluded) AS expected
        FROM totals WHERE actual<10 OR actual<>least(10,segment_size-excluded) ORDER BY request_key
    """).df()
    wrong = lengths[lengths.actual!=lengths.expected]
    # регламент ограничивает размер итогового файла пятью мегабайтами
    if invalid or not wrong.empty or path.stat().st_size>5_000_000:
        raise ValueError(f"CSV не прошёл проверку. Недопустимых объявлений {invalid}. Неверная длина {wrong.head().to_dict('records')}")
    return {"requests":len(rows),"items":len(entries),"bytes":path.stat().st_size,
            "short_rows":lengths.to_dict("records")}


# читаем строки признаков из выбранных временных срезов
def feature_source(folders):
    return "read_parquet([" + ",".join(f"'{(folder/'features.parquet').as_posix()}'" for folder in folders) + "])"


# собираем группы модели в порядке срезов и запросов
def mixed_groups(folders):
    return f"""
        SELECT * FROM {feature_source(folders)}
        WINDOW w AS (PARTITION BY fold_day,request_key)
        QUALIFY min(label) OVER w < max(label) OVER w
    """


# считаем объёмы заново по каждому дню и этапу
def fold_volumes(db, folders):
    populations = ",".join(f"'{(folder/'population.parquet').as_posix()}'" for folder in folders)
    stage = "CASE WHEN fold_day<=-5 THEN 'train' WHEN fold_day<-1 THEN 'validation' ELSE 'control' END"
    population = db.execute(f"""
        WITH population AS (SELECT *,{stage} AS stage FROM read_parquet([{populations}]))
        SELECT stage,fold_day,count(DISTINCT user_id) AS users_before,
            count(DISTINCT user_id) FILTER(WHERE selected) AS users_selected,
            round(100.0*users_selected/nullif(users_before,0),4) AS users_pct,
            sum(requests_before)::BIGINT AS requests_before,
            sum(requests_before) FILTER(WHERE selected)::BIGINT AS requests_selected,
            sum(with_targets)::BIGINT AS requests_with_targets
        FROM population GROUP BY GROUPING SETS ((stage,fold_day),(stage),())
        ORDER BY stage,fold_day
    """).df()
    pairs = db.execute(f"""
        WITH pairs AS (SELECT *,{stage} AS stage FROM ({mixed_groups(folders)}))
        SELECT stage,fold_day,count(DISTINCT user_id) AS fit_users,
            count(DISTINCT (fold_day,request_key)) AS fit_groups,
            count(*) AS fit_pairs,sum(label)::BIGINT AS fit_positives
        FROM pairs GROUP BY GROUPING SETS ((stage,fold_day),(stage),())
    """).df()
    return population.merge(pairs,on=["stage","fold_day"],how="left",validate="one_to_one")


# обучаем ранжировщик с общими параметрами
def fit_ranker(db, training):
    from catboost import CatBoostRanker, Pool
    from features import FEATURE_NAMES

    started = perf_counter()
    inputs = list(FEATURE_NAMES)
    rows = db.execute(f"""
        SELECT fold_day,request_key,label,{','.join(inputs)}
        FROM ({mixed_groups(training)}) ORDER BY fold_day,request_key,pos
    """).df()
    groups = pd.factorize(pd.MultiIndex.from_frame(rows[["fold_day","request_key"]]),sort=False)[0]
    pool = Pool(rows[inputs],label=rows.label,group_id=groups)
    model = CatBoostRanker(
        # число деревьев в модели
        iterations=144,
        # максимальная глубина дерева
        depth=6,
        # вклад каждого нового дерева
        learning_rate=0.05,
        # функция потерь для ранжирования кандидатов внутри запроса
        loss_function="YetiRank",
        random_seed=SEED,
        # число потоков обучения
        thread_count=6,
        allow_writing_files=False,
        verbose=False,
        # метрика оценивает только первые десять позиций
        eval_metric="NDCG:top=10",
    )
    model.fit(pool)
    assert tuple(model.feature_names_)==FEATURE_NAMES
    return model,{"groups":len(set(groups)),"pairs":len(rows),"positives":int(rows.label.sum()),
                  "seconds":perf_counter()-started}


# измеряем качество модели и верхнюю границу генератора на одних запросах
def evaluate(db, folders, model):
    result = []
    for day,folder in folders.items():
        columns = ["request_key","item_id",*model.feature_names_]
        rows = db.execute(f"SELECT {','.join(columns)} FROM {feature_source([folder])}").df()
        rows["score"] = model.predict(rows[model.feature_names_])
        db.register("prediction",rows[["request_key","item_id","pos","score"]])
        db.execute(f"""
            CREATE OR REPLACE TEMP TABLE ranked AS SELECT request_key,item_id,
                row_number() OVER(PARTITION BY request_key ORDER BY score DESC,pos,item_id) AS pos
            FROM prediction;
            CREATE OR REPLACE TEMP TABLE req AS SELECT request_key,target_n FROM '{(folder/'requests.parquet').as_posix()}';
            CREATE OR REPLACE TEMP TABLE targets AS SELECT * FROM '{(folder/'targets.parquet').as_posix()}'
        """).fetchall()
        db.unregister("prediction")
        count,recall,ndcg,oracle = metrics(db,"ranked")
        without_targets = db.execute("SELECT count(*) FROM req WHERE target_n=0").fetchone()[0]
        result.append({"day":day,"requests":count,"without_targets":without_targets,
                       "recall":recall,"ndcg":ndcg,"oracle":oracle})
    return pd.DataFrame(result)


# сортируем допустимые рекомендации и проверяем новый ответ перед заменой файла
def export_answer(db,model,destination):
    inputs = list(dict.fromkeys(("pos",*model.feature_names_)))
    count = db.execute("SELECT coalesce(max(request_key)+1,0) FROM req").fetchone()[0]
    pending = destination.with_suffix(".pending.csv")
    predicted = []
    with pending.open("w",encoding="utf-8",newline="") as file:
        writer = csv.writer(file,lineterminator="\n")
        writer.writerow(("request_id","item_ids"))
        # ранжируем по три тысячи запросов за раз для ограничения памяти
        for lower in range(0,count,3000):
            upper = lower+3000
            rows = db.execute(f"SELECT request_key,item_id,{','.join(inputs)} FROM features WHERE request_key>={lower} AND request_key<{upper}").df()
            rows["score"] = model.predict(rows[model.feature_names_]) if len(rows) else []
            db.register("prediction",rows[["request_key","item_id","pos","score"]])
            result = db.execute(f"""
                WITH ranked AS (
                    SELECT request_key,item_id,row_number() OVER(PARTITION BY request_key ORDER BY score DESC,pos,item_id) AS rank
                    FROM prediction
                ), lists AS (
                    -- в итоговый список попадает до десяти лучших объявлений
                    SELECT request_key,string_agg(item_id::VARCHAR,' ' ORDER BY rank) AS items
                    FROM ranked WHERE rank<=10 GROUP BY request_key
                )
                SELECT request_id,coalesce(items,'') FROM req LEFT JOIN lists USING(request_key)
                WHERE request_key>={lower} AND request_key<{upper} ORDER BY request_key
            """).fetchall()
            db.unregister("prediction")
            predicted.extend(result)
            writer.writerows(result)
    checks = verify_csv(db,pending,predicted)
    pending.replace(destination)
    return checks
