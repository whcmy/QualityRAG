"""供问答路由查询的月度样例数据。"""
import sqlite3,csv
from pathlib import Path
P=Path(__file__).resolve().parent
def connect():
    db=sqlite3.connect(':memory:')
    db.row_factory=sqlite3.Row
    db.execute('CREATE TABLE monthly(vid int,vendor text,month int,qty int,mins int,records int,rqty int,rmins int,dups int,PRIMARY KEY(vid,month))')
    with (P/'monthly.csv').open(encoding='utf-8-sig') as f:
        rows=csv.reader(f)
        next(rows)
        db.executemany('INSERT INTO monthly VALUES (?,?,?,?,?,?,?,?,?)',rows)
    return db

