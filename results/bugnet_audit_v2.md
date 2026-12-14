# BugNet Label Agreement Audit

Rows audited: **30**

## Human label counts

| Human label | Rows |
| --- | ---: |
| off_by_one | 6 |
| wrong_variable | 7 |
| array_indexing | 6 |
| missing_reset | 2 |
| other | 9 |

## Suggestion precision

| auto_suggestion | Suggested rows | Agrees with label | Precision |
| --- | ---: | ---: | ---: |
| off_by_one | 10 | 6 | 60.0% |
| wrong_variable | 10 | 6 | 60.0% |
| array_indexing | 0 | 0 | n/a |
| missing_reset | 10 | 1 | 10.0% |
| other | 0 | 0 | n/a |

## Recall by human label

| Human label | Labeled rows | Recovered by rules | Recall |
| --- | ---: | ---: | ---: |
| off_by_one | 6 | 6 | 100.0% |
| wrong_variable | 7 | 6 | 85.7% |
| array_indexing | 6 | 0 | 0.0% |
| missing_reset | 2 | 1 | 50.0% |
| other | 9 | 0 | 0.0% |

## Confusion matrix

Rows are human labels; columns are `auto_suggestion`.

| Human label \ auto_suggestion | off_by_one | wrong_variable | array_indexing | missing_reset | other |
| --- | ---: | ---: | ---: | ---: | ---: |
| off_by_one | 6 | 0 | 0 | 0 | 0 |
| wrong_variable | 1 | 6 | 0 | 0 | 0 |
| array_indexing | 2 | 3 | 0 | 1 | 0 |
| missing_reset | 0 | 1 | 0 | 1 | 0 |
| other | 1 | 0 | 0 | 8 | 0 |

## Overall agreement

- Cohen's kappa: **0.3200**
- Exact agreement: **13/30 (43.3%)**

## Largest disagreements

Categorical labels have no distance scale, so all mismatches tie; the first ten in input order are listed.

| problem_id | diff_tokens | label | auto_suggestion |
| --- | --- | --- | --- |
| p01140 | i@L76 -> 0@L76; +@L76 -> <delete>@-; 1@L76 -> <delete>@- | wrong_variable | off_by_one |
| p02407 | -@L14 -> <delete>@-; 1@L14 -> <delete>@-; <@L17 -> <=@L17 | array_indexing | off_by_one |
| p02549 | l@L25 -> r@L25; <insert>@- -> +@L25; <insert>@- -> 1@L25 | other | off_by_one |
| p02555 | 2005@L23 -> s@L23; <insert>@- -> +@L23; <insert>@- -> 1@L23 | array_indexing | off_by_one |
| p01140 | m@L26 -> n@L26 | array_indexing | wrong_variable |
| p02235 | clear@L25 -> shrink_to_fit@L25 | missing_reset | wrong_variable |
| p02410 | n@L13 -> m@L13 | array_indexing | wrong_variable |
| p02410 | m@L8 -> n@L8 | array_indexing | wrong_variable |
| p00002 | iostream@L1 -> stdio@L1; <insert>@- -> .@L1; <insert>@- -> h@L1; count@L4 -> a@L4; <insert>@- -> =@L4; <insert>@- -> 0@L4; <insert>@- -> ;@L4; <insert>@- -> int@L5; <insert>@- -> b@L5; <insert>@- -> =@L5; <insert>@- -> 0@L5; <insert>@- -> ;@L5; <insert>@- -> int@L6; <insert>@- -> ans@L6; <insert>@- -> =@L6; <insert>@- -> 0@L6; <insert>@- -> ;@L6; <insert>@- -> while@L7; <insert>@- -> (@L7; <insert>@- -> scanf@L7; <insert>@- -> (@L7; <insert>@- -> "%d,%d"@L7; ,@L4 -> )@L7; tmp@L4 -> !=@L7; ;@L4 -> EOF@L7; while@L6 -> <delete>@-; (@L6 -> <delete>@-; std@L6 -> <delete>@-; ::@L6 -> <delete>@-; cin@L6 -> <delete>@-; >>@L6 -> <delete>@-; a@L6 -> <delete>@-; >>@L6 -> <delete>@-; b@L6 -> <delete>@-; count@L7 -> <delete>@-; =@L7 -> <delete>@-; 0@L7 -> <delete>@-; ;@L7 -> <delete>@-; tmp@L8 -> <delete>@-; =@L8 -> <delete>@-; +@L8 -> +=@L8; tmp@L9 -> 1@L9; >@L9 -> )@L9; <insert>@- -> {@L9; <insert>@- -> a@L10; <insert>@- -> /=@L10; <insert>@- -> 10@L10; <insert>@- -> ;@L10; <insert>@- -> ans@L11; <insert>@- -> ++@L11; <insert>@- -> ;@L11; <insert>@- -> if@L12; <insert>@- -> (@L12; <insert>@- -> a@L12; <insert>@- -> =@L12; count@L10 -> printf@L13; ++@L10 -> (@L13; <insert>@- -> "%d"@L13; <insert>@- -> ,@L13; <insert>@- -> ans@L13; <insert>@- -> )@L13; tmp@L11 -> <delete>@-; /=@L11 -> <delete>@-; 10@L11 -> <delete>@-; ;@L11 -> <delete>@-; }@L12 -> <delete>@-; std@L13 -> <delete>@-; ::@L13 -> <delete>@-; cout@L13 -> <delete>@-; <<@L13 -> <delete>@-; count@L13 -> <delete>@-; <<@L13 -> <delete>@-; std@L13 -> <delete>@-; ::@L13 -> <delete>@-; endl@L13 -> <delete>@-; ;@L13 -> <delete>@-; }@L14 -> <delete>@-; return@L15 -> <delete>@-; 0@L15 -> <delete>@-; ;@L15 -> <delete>@-; }@L16 -> <delete>@- | other | missing_reset |
| p00002 | <insert>@- -> [@L10; <insert>@- -> 3@L10; <insert>@- -> ]@L10; <insert>@- -> ;@L10; <insert>@- -> int@L11; <insert>@- -> i@L11; while@L13 -> for@L14; <insert>@- -> i@L14; <insert>@- -> =@L14; <insert>@- -> 0@L14; <insert>@- -> ;@L14; <insert>@- -> i@L14; <insert>@- -> <@L14; <insert>@- -> 200@L14; <insert>@- -> ;@L14; <insert>@- -> i@L14; <insert>@- -> ++@L14; <insert>@- -> )@L14; <insert>@- -> {@L14; )@L13 -> ;@L15; {@L13 -> <delete>@-; <insert>@- -> [@L18; <insert>@- -> i@L18; <insert>@- -> ]@L18; cout@L17 -> <delete>@-; <<@L17 -> <delete>@-; size@L17 -> <delete>@-; <<@L17 -> <delete>@-; endl@L17 -> <delete>@-; ;@L17 -> <delete>@-; if@L19 -> }@L20; <insert>@- -> for@L21; <insert>@- -> i@L21; <insert>@- -> =@L21; <insert>@- -> 0@L21; <insert>@- -> ;@L21; <insert>@- -> i@L21; <insert>@- -> <@L21; ==@L19 -> ;@L21; 199@L19 -> i@L21; <insert>@- -> ++@L21; break@L20 -> <delete>@-; ;@L20 -> <delete>@-; }@L21 -> <delete>@-; }@L22 -> <delete>@- | other | missing_reset |
