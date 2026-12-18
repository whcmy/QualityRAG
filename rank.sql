-- 严格按时间切分。排名只看初选期，缺失的后续记录单独标识。
WITH hist AS (
 SELECT vid,max(vendor) AS vendor,sum(qty-:d*rqty) AS qty,sum(mins-:d*rmins) AS mins,
        sum(records-:d*dups) AS records FROM monthly
 WHERE month>=:begin AND month<:cut GROUP BY vid
), ranked AS (
 SELECT *,row_number() over(ORDER BY qty DESC,vid) AS rq,
          row_number() over(ORDER BY mins DESC,vid) AS rm FROM hist
), later AS (
 SELECT vid,sum(qty-:d*rqty) AS qty2,sum(mins-:d*rmins) AS mins2 FROM monthly
 WHERE month>=:cut AND month<:end GROUP BY vid
)
SELECT r.*,coalesce(l.qty2,0) AS qty2,coalesce(l.mins2,0) AS mins2,
       l.vid IS NOT NULL AS seen
FROM ranked r LEFT JOIN later l USING(vid) ORDER BY rm
