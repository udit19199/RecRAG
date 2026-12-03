Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 7 items.

=== ITEM id=6365886af89d722f ===
Gold sentences and facts:
Sentence 0: The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened a silversmith's business after his retirement from the game.
  Fact 0.0: The Trophy was stolen from a display in the shop window of W. Shillcock, a football fitter, in Newton Row, Birmingham.
  Fact 0.1: The Trophy was stolen after the Final.
  Fact 0.2: The Trophy was never recovered, despite a £10 reward.
  Fact 0.3: According to the Police, the Trophy was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning.
  Fact 0.4: Cash was taken from a drawer along with the Trophy.
  Fact 0.5: The cup was replaced by a copy of the original.
  Fact 0.6: The copy was made by Howard Vaughton.
  Fact 0.7: Howard Vaughton is a former Aston Villa player.
  Fact 0.8: Howard Vaughton is an England international.
  Fact 0.9: Howard Vaughton opened a silversmith's business after his retirement from the game.
Sentence 1: Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup 1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final 27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
  Fact 1.0: On 5 November 1887 at Wellington Road, home team Aston Villa had a score of 4-0 in the FA Cup 2nd Round.
  Fact 1.1: On 23 March 1901 at Muntz Street, home team Small Heath had a score of 0-0 in the FA Cup Quarter Final.
  Fact 1.2: On 27 March 1901 at Villa Park, home team Aston Villa had a score of 1-0 in the FA Cup Quarter Final replay.
  Fact 1.3: On 23 May 1963 at St Andrew's, home team Birmingham City had a score of 3-1 in the League Cup Final 1st leg, with attendance 31,850.
  Fact 1.4: On 27 May 1963 at Villa Park, home team Aston Villa had a score of 0-0 in the League Cup Final 2nd leg, with attendance 37,921.
  Fact 1.5: On 27 September 1988 at St Andrew's, home team Birmingham City had a score of 0-2 in the League Cup 2nd Round 1st leg.
  Fact 1.6: On 12 October 1988 at Villa Park, home team Aston Villa had a score of 5-0 in the League Cup 2nd Round 2nd leg.
  Fact 1.7: On 9 November 1988 at Villa Park, home team Aston Villa had a score of 6-0 in the Full Members Cup 1st Round, with attendance 8,324.
  Fact 1.8: On 21 September 1993 at St Andrew's, home team Birmingham City had a score of 0-1 in the League Cup 2nd Round 1st leg, with attendance 27,815.
  Fact 1.9: On 6 October 1993 at Villa Park, home team Aston Villa had a score of 1-0 in the League Cup 2nd Round 2nd leg, with attendance 35,856.
  Fact 1.10: On 1 December 2010 at St Andrew's, home team Birmingham City had a score of 2-1 in the League Cup Quarter Final, with attendance 27,679.
  Fact 1.11: On 22 September 2015 at Villa Park, home team Aston Villa had a score of 1-0 in the League Cup 3rd Round, with attendance 34,442.
Sentence 2: He spent the vast majority of his playing career at Birmingham City, for whom he made 405 appearances in all competitions. He joined the club as an amateur in 1957 when he left school, and turned professional in May 1959. He also played for Aston Villa and in non-league football for Atherstone Town. He went on to coach in England and abroad, and was employed as chief scout by Leicester City and Aston Villa. He was capped for England at youth level.
  Fact 2.0: This player spent the vast majority of his playing career at Birmingham City.
  Fact 2.1: This player made 405 appearances for Birmingham City in all competitions.
  Fact 2.2: This player joined Birmingham City as an amateur in 1957 when he left school.
  Fact 2.3: This player turned professional at Birmingham City in May 1959.
  Fact 2.4: This player also played for Aston Villa.
  Fact 2.5: This player also played in non-league football for Atherstone Town.
  Fact 2.6: This player went on to coach in England and abroad.
  Fact 2.7: This player was employed as chief scout by Leicester City.
  Fact 2.8: This player was employed as chief scout by Aston Villa.
  Fact 2.9: This player was capped for England at youth level.

Retrieved items:
<item 1>
1931 FA Cup Final
The 1931 FA Cup Final was a football match between West Bromwich Albion and Birmingham, played on 25 April 1931 at the original Wembley Stadium in London. The
showpiece event was the final match of the 1930–31 staging of English football's primary cup competition, the Football Association Challenge Cup (better known
as the FA Cup). The match was the 56th FA Cup Final, the ninth to be played at Wembley.
</item 1>

<item 2>
1872 FA Cup Final
The 1872 FA Cup Final was a football match between Wanderers and Royal Engineers on 16 March 1872 at Kennington Oval in London. It was the final of the first
staging of the Football Association Challenge Cup (known in the modern era as the FA Cup), which became the primary cup competition in English football and the
oldest football competition in the world. Fifteen teams entered the competition in its first season and, due to the rules in place at the time, Wanderers
reached the final having won only one match in the four preceding rounds. In the semi-finals, they drew with the Scottish club Queen's Park, but reached the
final when the Scots withdrew from the competition as they could not afford to return to London for a replay.
</item 2>

<item 3>
1894–95 FA Cup
The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered
despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash
from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened
a silversmith's business after his retirement from the game.
</item 3>

<item 4>
1923 FA Cup Final
The 1923 FA Cup Final was an association football match between Bolton Wanderers and West Ham United on 28 April 1923 at the original Wembley Stadium in London.
The showpiece match of English football's primary cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the first
football match to be played at Wembley Stadium. King George V was in attendance to present the trophy to the winning team.
</item 4>

<item 5>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 5>

<item 6>
Malcolm Beard
He spent the vast majority of his playing career at Birmingham City, for whom he made 405 appearances in all competitions. He joined the club as an amateur in
1957 when he left school, and turned professional in May 1959. He also played for Aston Villa and in non-league football for Atherstone Town. He went on to
coach in England and abroad, and was employed as chief scout by Leicester City and Aston Villa. He was capped for England at youth level.
</item 6>

<item 7>
Manchester United F.C.
Following an eighth-place finish in the 1969–70 season and a poor start to the 1970–71 season, Busby was persuaded to temporarily resume managerial duties, and
McGuinness returned to his position as reserve team coach. In June 1971, Frank O'Farrell was appointed as manager, but lasted less than 18 months before being
replaced by Tommy Docherty in December 1972. Docherty saved Manchester United from relegation that season, only to see them relegated in 1974; by that time the
trio of Best, Law, and Charlton had left the club. The team won promotion at the first attempt and reached the FA Cup final in 1976, but were beaten by
Southampton. They reached the final again in 1977, beating Liverpool 2–1. Docherty was dismissed shortly afterwards, following the revelation of his affair with
the club physiotherapist's wife.Dave Sexton replaced Docherty as manager in the summer of 1977.
</item 7>

<item 8>
Nottingham Forest F.C.
Forest were founder members of the Football Alliance in 1889 before joining the Football League in 1892. They have since mostly competed in the top two League
tiers except five seasons in the third tier. Forest won the FA Cup in 1898 and 1959. Their most successful period was in the management reign of Brian Clough
and Peter Taylor between 1976 and 1982. With Forest they won the 1977 -- 78 Football League title followed by the 1979 and 1980 European Cups. They also won two
Football League Cups at Forest together. After Taylor left Clough won two more League Cups and two Full Members Cups.
</item 8>

<item 9>
Manchester United F.C.
Despite major signings, including Joe Jordan, Gordon McQueen, Gary Bailey, and Ray Wilkins, the team failed to achieve any significant results; they finished in
the top two in 1979–80 and lost to Arsenal in the 1979 FA Cup Final. Sexton was dismissed in 1981, even though the team won the last seven games under his
direction. He was replaced by Ron Atkinson, who immediately broke the British record transfer fee to sign Bryan Robson from West Bromwich Albion. Under
Atkinson, Manchester United won the FA Cup twice in three years – in 1983 and 1985. In 1985–86, after 13 wins and two draws in its first 15 matches, the club
was favourite to win the league, but finished in fourth place. The following season, with the club in danger of relegation by November, Atkinson was dismissed.
</item 9>

<item 10>
1914 FA Cup Final
The 1914 FA Cup Final was a football match between Burnley and Liverpool on 25 April 1914 at Crystal Palace, London. It was the final match of the 1913–14 FA
Cup, the 43rd season of the country's primary cup competition, the Football Association Challenge Cup, better known as the FA Cup. Both teams were appearing in
their first final.
</item 10>
=== END ITEM id=6365886af89d722f ===

=== ITEM id=7011b94b0418ef31 ===
Gold sentences and facts:
Sentence 0: Frost at Christmas (1984) is the first of the series of novels written by R. D. Wingfield, the creator of the character Detective Inspector Jack Frost, who is more famously known in the television series "A Touch of Frost", where the character is played by Sir David Jason. This novel was adapted into the TV episode 'Care and Protection', which was also the first in the series.
  Fact 0.0: Frost at Christmas (1984) is the first of the series of novels written by R. D. Wingfield.
  Fact 0.1: R. D. Wingfield created the character Detective Inspector Jack Frost.
  Fact 0.2: Jack Frost is more famously known in the television series 'A Touch of Frost'.
  Fact 0.3: In the television series 'A Touch of Frost', the character Jack Frost is played by Sir David Jason.
  Fact 0.4: The Frost at Christmas novel was adapted into the TV episode 'Care and Protection'.
  Fact 0.5: 'Care and Protection' was the first episode in the series.
Sentence 1: The film stars Tim Allen returning as Scott Calvin / Santa Claus and Martin Short as Jack Frost. Allen and Short had previously worked together in the 1997 Disney comedy feature film, Jungle 2 Jungle. Most of the supporting actors from the first two films reprise their roles, with the exception of David Krumholtz, who played Bernard the Arch - elf. As a result of his absence, Curtis (played by Spencer Breslin), who was previously the Assistant Head Elf, has now been promoted to Bernard's former position. Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary. This was Peter Boyle's final film to be released before he died from cancer one month after its release. (The 2008 film All Roads Lead Home would be released posthumously.)
  Fact 1.0: The film stars Tim Allen returning as Scott Calvin / Santa Claus.
  Fact 1.1: The film stars Martin Short as Jack Frost.
  Fact 1.2: Allen and Short had previously worked together in the 1997 Disney comedy feature film Jungle 2 Jungle.
  Fact 1.3: Most of the supporting actors from the first two films reprise their roles.
  Fact 1.4: David Krumholtz is the exception to the supporting actors reprising their roles.
  Fact 1.5: David Krumholtz played Bernard the Arch-elf and is absent from this film.
  Fact 1.6: Curtis, played by Spencer Breslin, was previously the Assistant Head Elf.
  Fact 1.7: Curtis has been promoted to Bernard's former position.
  Fact 1.8: Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary.
  Fact 1.9: This was Peter Boyle's final film to be released before he died from cancer one month after its release.
  Fact 1.10: The 2008 film All Roads Lead Home would be released posthumously.

Retrieved items:
<item 1>
Miracle on 34th Street
Attorney Fred Gailey (John Payne), Doris's neighbor, takes the young divorcée's daughter Susan (Natalie Wood) to see Santa. Doris has raised her to not believe
in fairy tales, but Susan is shaken after seeing Kris speak Dutch with a girl who does not know English. Doris asks Kringle to tell Susan that he is not Santa,
but he insists that he is.
</item 1>

<item 2>
David Krumholtz
David Krumholtz (born May 15, 1978) is an American actor. He played Charlie Eppes in the CBS drama series Numb3rs. He also played Seth Goldstein in the Harold &
Kumar film series and Bernard the Elf in the Santa Clause film series.
</item 2>

<item 3>
A Touch of Frost
The series stars David Jason as Detective Inspector William Edward ``Jack ''Frost, an experienced and dedicated detective who frequently clashes with his
superiors. In his cases, Frost is usually assisted by a variety of different detective sergeants or constables, with each bringing a different slant to the
particular case. Comic relief is provided by Frost's interactions with the bureaucratically - minded Superintendent Norman`` Horn - rimmed Harry'' Mullett,
played by Bruce Alexander.
</item 3>

<item 4>
The Santa Clause 2
Released on November 1, 2002, the film received mixed reviews from critics and grossed $172 million worldwide on a $65 million budget. It was followed by
another sequel, The Santa Clause 3: The Escape Clause, released in 2006.
</item 4>

<item 5>
Santa Claus Is Comin' to Town (film)
Santa Claus Is Comin 'to Town is a 1970 Christmas stop motion animated television special produced by Rankin / Bass Productions. The film stars Fred Astaire as
the narrator S.D. Kluger, Mickey Rooney as Kris Kringle / Santa Claus, Keenan Wynn as the Winter Warlock, and Paul Frees in various roles. The film tells the
story of how Santa Claus and several Claus - related Christmas traditions came to be. It is based on the hit Christmas song Santa Claus Is Comin' to Town, which
was introduced on radio by Eddie Cantor in 1934, and the story of Saint Nicholas.
</item 5>

<item 6>
The Santa Clause 3: The Escape Clause
The film stars Tim Allen returning as Scott Calvin / Santa Claus and Martin Short as Jack Frost. Allen and Short had previously worked together in the 1997
Disney comedy feature film, Jungle 2 Jungle. Most of the supporting actors from the first two films reprise their roles, with the exception of David Krumholtz,
who played Bernard the Arch - elf. As a result of his absence, Curtis (played by Spencer Breslin), who was previously the Assistant Head Elf, has now been
promoted to Bernard's former position. Like the previous film, this film was shot in the Canadian cities of Vancouver and Calgary. This was Peter Boyle's final
film to be released before he died from cancer one month after its release. (The 2008 film All Roads Lead Home would be released posthumously.)
</item 6>

<item 7>
The Spirit of Christmas (short film)
Spirit of Christmas is the name of two different animated short films made by Trey Parker and Matt Stone. They are precursors to the animated series "South
Park". To differentiate the two, they are often referred to as Jesus vs. Frosty (1992) and Jesus vs. Santa (1995).
</item 7>

<item 8>
Miracle on 34th Street
Kris Kringle (Edmund Gwenn) is indignant to find that the man assigned to play Santa in the annual Macy's Thanksgiving Day Parade (Percy Helton) is intoxicated.
When he complains to event director Doris Walker (Maureen O'Hara), she persuades Kris to take his place. He does so well, he is hired to play Santa at Macy's
flagship New York City store on 34th Street.
</item 8>

<item 9>
Frost at Christmas
Frost at Christmas (1984) is the first of the series of novels written by R. D. Wingfield, the creator of the character Detective Inspector Jack Frost, who is
more famously known in the television series "A Touch of Frost", where the character is played by Sir David Jason. This novel was adapted into the TV episode
'Care and Protection', which was also the first in the series.
</item 9>

<item 10>
The Santa Clause
The Santa Clause is a 1994 American Christmas fantasy family comedy film directed by John Pasquin. The first film in the Santa Clause film series, it stars Tim
Allen as Scott Calvin, an ordinary man who accidentally causes Santa Claus to fall from his roof on Christmas Eve. When he and his young son, Charlie, finish
St. Nick's trip and deliveries, they go to the North Pole where Scott learns that he must become the new Santa and convince those he loves that he is indeed
Father Christmas.
</item 10>
=== END ITEM id=7011b94b0418ef31 ===

=== ITEM id=8177aa2aa97eaedc ===
Gold sentences and facts:
Sentence 0: Southeast Library's building was designed by master architect Ralph Rapson and originally functioned as a credit union for university and state employees. It opened as a library in 1967. The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December 29, 1966. It opened as the new Southeast Library on December 26, 1967.
  Fact 0.0: Southeast Library's building was designed by master architect Ralph Rapson.
  Fact 0.1: The Southeast Library building originally functioned as a credit union for university and state employees.
  Fact 0.2: The building opened as a library in 1967.
  Fact 0.3: The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased on December 29, 1966, to be converted into a library.
  Fact 0.4: The Southeast Library opened as the new library on December 26, 1967.
Sentence 1: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 1.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 1.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 1.2: The Mississippi River flows entirely in the United States, although its drainage basin reaches into Canada.
  Fact 1.3: The Mississippi River rises in northern Minnesota.
  Fact 1.4: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 1.5: The Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces.
  Fact 1.6: The Mississippi's watershed lies between the Rocky and Appalachian Mountains.
  Fact 1.7: The Mississippi ranks as the fourth-longest river in the world.
  Fact 1.8: The Mississippi ranks as the fifteenth-largest river in the world by discharge.
  Fact 1.9: The Mississippi River borders or passes through Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
Sentence 2: Riverside Plaza is a modernist and brutalist apartment complex designed by Ralph Rapson that opened in Minneapolis, Minnesota in 1973. Situated on the edge of downtown Minneapolis in the Cedar-Riverside neighborhood, and next to both the University of Minnesota's West Bank and Augsburg University, the site contains the 39-story McKnight Building, the tallest structure outside of the city's central business district. Initially known as Cedar Square West, exterior shots of the complex were featured on television as the residence of Mary Richards in sixth and seventh seasons of "The Mary Tyler Moore Show".
  Fact 2.0: Riverside Plaza is a modernist and brutalist apartment complex designed by Ralph Rapson.
  Fact 2.1: Riverside Plaza opened in Minneapolis, Minnesota in 1973.
  Fact 2.2: Riverside Plaza is situated on the edge of downtown Minneapolis in the Cedar-Riverside neighborhood.
  Fact 2.3: Riverside Plaza is next to both the University of Minnesota's West Bank and Augsburg University.
  Fact 2.4: The Riverside Plaza site contains the 39-story McKnight Building.
  Fact 2.5: The McKnight Building is the tallest structure outside the city's central business district.
  Fact 2.6: Riverside Plaza was initially known as Cedar Square West.
  Fact 2.7: Exterior shots of Riverside Plaza were featured on television as the residence of Mary Richards in the sixth and seventh seasons of "The Mary Tyler Moore Show."
Sentence 3: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 3.0: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River.
  Fact 3.1: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 3.2: Minneapolis has 13 lakes, wetlands, the Mississippi River, creeks and waterfalls.
  Fact 3.3: Many of Minneapolis's lakes are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 3.4: Minneapolis was once the world's flour milling capital.
  Fact 3.5: Minneapolis was a hub for timber.
  Fact 3.6: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 3.7: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 3.8: The Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 3.9: Minneapolis is an integral link to the global economy.
  Fact 3.10: Minneapolis is categorized as a global city.

Retrieved items:
<item 1>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 1>

<item 2>
Linden Hills Library
Linden Hills Library is a public library in the Linden Hills neighborhood of southwest Minneapolis, Minnesota, United States. The branch library originally
opened in 1911 on the first floor of the Lake Harriet Commercial Club building. In 1931, under the leadership of Minneapolis Public Library's chief librarian
Gratia Countryman, the library moved into its own building on 2900 West 43rd Street. Area resident Joseph Victor Vanderbilt designed the library in the Tudor
Revival style. Head librarian Edith Frost served for over thirty years. The library has also hosted community groups such as children's clubs, neighborhood
groups, and women's organizations. The library was listed on the National Register of Historic Places in 2000 and renovated in 2002.
</item 2>

<item 3>
Delaware Memorial Bridge
The Delaware Memorial Bridge is a twin suspension bridge crossing the Delaware River. The toll bridges carry Interstate 295 and U.S. Route 40 between Delaware
and New Jersey. The bridge was designed by the firm known today as HNTB with consulting help from engineer Othmar Ammann, whose other designs include the Walt
Whitman Bridge (which is similar in appearance, except for the fact that it is a single span) and Verrazzano-Narrows Bridge. It is also one of only two
crossings of the Delaware River with both U.S. Highway and Interstate Highway designations, the other being the Benjamin Franklin Bridge.
</item 3>

<item 4>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 4>

<item 5>
Wichita City Carnegie Library Building
The Wichita City Carnegie Library Building located at 220 S. Main Street in Wichita, Kansas, Sedgwick County, Kansas, United States, is a Carnegie library built
in 1915. It was listed on the National Register of Historic Places in 1987. The two-story, limestone Beaux Arts building stands in the southwestern part of
Wichita's central business district, directly south of the old City Hall. Its façade orientation is west. The building measures approximately one hundred and
twenty-eight feet from north to south and eighty-three feet from east to west. After the completion of Wichita's present library in 1966, the Wichita City
Carnegie Library Building served as city offices and the municipal court until the Wichita Omnisphere and Science Center established its tenancy in 1976,
followed by changing tenants.
</item 5>

<item 6>
10th Avenue Bridge
The 10th Avenue Bridge crosses the Mississippi River near downtown Minneapolis, Minnesota and also in proximity to the University of Minnesota. The bridge was
formerly called the Cedar Avenue Bridge from days prior to the construction of the I-35W bridge when it connected to Cedar Ave. The bridge connects 10th Avenue
Southeast, on the east side of the Mississippi River to 19th Avenue South, on the west side. The bridge is considered the crowning achievement of Minneapolis
city engineer Kristoffer Olsen Oustad, who was one of four prominent Norwegian-American men who designed major structures in the region. It was added to the
National Register of Historic Places in 1989, and also marks the downstream boundary of the Saint Anthony Falls Historic District. During the days immediately
following the I-35W bridge collapse, the 10th Avenue Bridge was closed to traffic, then later reopened; it was one of the most used locations from which to view
the wreckage and the recovery efforts.
</item 6>

<item 7>
Southeast Library
Southeast Library's building was designed by master architect Ralph Rapson and originally functioned as a credit union for university and state employees. It
opened as a library in 1967. The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December
29, 1966. It opened as the new Southeast Library on December 26, 1967.
</item 7>

<item 8>
Oklahoma City
The city is roughly bisected by the North Canadian River (recently renamed the Oklahoma River inside city limits). The North Canadian once had sufficient flow
to flood every year, wreaking destruction on surrounding areas, including the central business district and the original Oklahoma City Zoo. In the 1940s, a dam
was built on the river to manage the flood control and reduced its level. In the 1990s, as part of the citywide revitalization project known as MAPS, the city
built a series of low-water dams, returning water to the portion of the river flowing near downtown. The city has three large lakes: Lake Hefner and Lake
Overholser, in the northwestern quarter of the city; and the largest, Lake Stanley Draper, in the sparsely populated far southeast portion of the city.
</item 8>

<item 9>
Mary Birdsall
Her Richmond home is a model of progressive architecture as espoused by Catherine Beecher, and is listed on the National Register of Historic Places. Birdsall
died in Philadelphia in 1894 and was interred at Earlham Cemetery in Richmond.
</item 9>

<item 10>
Central Library (Kansas City, Missouri)
The Central Library is the main library of the Kansas City Public Library system, which is located in the Library District of Downtown Kansas City, Missouri,
United States. It is situated at 14 West 10th Street, at the corner of West 10th Street and Baltimore Avenue, across Baltimore Avenue from the Kansas City Club
and up from the New York Life Building. It contains the administration of Kansas City's library system.
</item 10>
=== END ITEM id=8177aa2aa97eaedc ===

=== ITEM id=d90f3e3927ab84fe ===
Gold sentences and facts:
Sentence 0: Marcia Gay Harden won the Academy Award for Best Supporting Actress for portraying Lee Krasner, Pollock's wife. Ed Harris received an Academy Award nomination for Best Actor for his portrayal of Pollock. The film was a long-term personal project for Harris based on his previous reading of Pollock's biography.Ed Harris’s father had noticed that he resembled Pollock.
  Fact 0.0: Marcia Gay Harden won the Academy Award for Best Supporting Actress for portraying Lee Krasner.
  Fact 0.1: Lee Krasner was Pollock's wife.
  Fact 0.2: Ed Harris received an Academy Award nomination for Best Actor for his portrayal of Pollock.
  Fact 0.3: The film was a long-term personal project for Harris.
  Fact 0.4: The film was based on Harris's previous reading of Pollock's biography.
  Fact 0.5: Ed Harris's father had noticed that Ed Harris resembled Pollock.
Sentence 1: The LeMat revolver was a. 42 or. 36 caliber cap & ball black powder revolver invented by Jean Alexandre LeMat of New Orleans, which featured an unusual secondary 20 gauge smooth - bore barrel capable of firing buckshot. It saw service with the armed forces of the Confederate States of America during the American Civil War of 1861 -- 65 and the Army of the Government of National Defense during the Franco - Prussian War.
  Fact 1.0: The LeMat revolver was a .42 or .36 caliber cap & ball black powder revolver.
  Fact 1.1: The LeMat revolver was invented by Jean Alexandre LeMat of New Orleans.
  Fact 1.2: The LeMat revolver featured an unusual secondary 20 gauge smooth-bore barrel capable of firing buckshot.
  Fact 1.3: The LeMat revolver saw service with the armed forces of the Confederate States of America during the American Civil War of 1861-65.
  Fact 1.4: The LeMat revolver saw service with the Army of the Government of National Defense during the Franco-Prussian War.

Retrieved items:
<item 1>
Gun Lords of Stirrup Basin
Gun Lords of Stirrup Basin is a 1937 American Western film directed by Sam Newfield for Supreme Pictures. It stars Bob Steele, Louis Stanley, and Karl Hackett.
</item 1>

<item 2>
Shooter (TV series)
Shooter Promo art Genre Drama Action Thriller Based on Point of Impact by Stephen Hunter Developed by John Hlavin Starring Ryan Phillippe Shantel VanSanten
Cynthia Addai - Robinson Eddie McClintock Omar Epps Josh Stewart Gerald McRaney Composer (s) Bobby Krlic Country of origin United States Original language (s)
English No. of seasons No. of episodes 31 (list of episodes) Production Executive producer (s) Lorenzo di Bonaventura John Hlavin Stephen Levinson Mark Wahlberg
Producer (s) Ryan Phillippe Production location (s) Vancouver, British Columbia Santa Clarita, California Cinematography Michael Eley Jamie Reynoso Editor (s)
Gary D. Roach William Yeh Amy McGrath Zack Arnold Production company (s) Leverage Entertainment Closest to the Hole Productions Universal Cable Productions
Paramount Television Distributor NBCUniversal Television Distribution CBS Television Distribution Release Original network USA Network Original release November
15, 2016 (2016 - 11 - 15) -- September 13, 2018 (2018 - 09 - 13) External links Website
</item 2>

<item 3>
Westworld (TV series)
Nolan and Joy serve as executive producers, along with J.J. Abrams, Jerry Weintraub, and Bryan Burk. The first season was broadcast between October 2 and
December 4, 2016; it comprised ten episodes. In November 2016, HBO renewed the series for a ten - episode second season, which was broadcast from April 22 to
June 24, 2018. Westworld's debut on HBO had the network's highest viewership ratings for a premiere since the first episode of True Detective in 2014. Moreover,
the series ranks as the most - watched first season of any HBO original series. On May 1, 2018, Westworld was renewed for a third season.
</item 3>

<item 4>
John "Hannibal" Smith
Colonel John ``Hannibal ''Smith, played by George Peppard, is a fictional character and one of the four protagonists of the 1980s action - adventure television
series The A-Team. The producers originally had James Coburn in mind to play the part of Hannibal, but it eventually ended up going to Peppard.
</item 4>

<item 5>
Hank Schrader
Hank visits Saul's bodyguard Huell (Lavell Crawford) and manipulates him into believing that Walt has put a hit on him. Huell confesses that he and his partner
Kuby (Bill Burr) helped move Walt's money from a storage unit with a rental van, but that he does not know where Walt hid it. Hank then checks with the rental
company to learn that the van no longer has GPS. Hoping to learn the money's whereabouts, Hank and Jesse devise a plan to trick Walt. Jesse calls Walt claiming
that he has found the money and threatens to burn it if he does n't meet with him. Hank and Jesse follow Walt to the money's location via the cell phone signal.
Upon seeing that nobody is there, Walt realizes that Jesse has tricked him and calls his associate Jack Welker (Michael Bowen), telling him to bring his gang of
neo-Nazis to kill Jesse. He calls off the hit when he sees Hank and Gomez are accompanying Jesse. Walt gives himself up and lets Hank arrest him. When Jack's
crew arrive, a gunfight erupts in which Gomez is killed and Hank is wounded.
</item 5>

<item 6>
The Master Gunfighter
The Master Gunfighter is a film released in 1975 in Panavision, written and produced by Tom Laughlin, who also played the lead as Finley. "The Master
Gunfighter" is mainly a remake of the 1969 Japanese film "Goyokin", although the story revolves around a true incident in the early 1800s involving massacred
Indians that occurred in the vicinity of Goleta, California.
</item 6>

<item 7>
Terminator (character)
Cyberdyne Systems Series T-800 / T-850 Model 101, or "The Terminator", is a fictional character from the "Terminator" franchise portrayed by both Arnold
Schwarzenegger and numerous actor stand-ins digitally overlaid with Schwarzenegger's likeness. The Terminator itself is part of a series of machines created by
Skynet for infiltration-based assassination missions, and while an android for its appearance resembling a human, it is described as a cybernetic organism
consisting of living tissue over a robotic endoskeleton.
</item 7>

<item 8>
Walker, Texas Ranger
Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra
Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker
Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco
Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
</item 8>

<item 9>
Pollock (film)
Marcia Gay Harden won the Academy Award for Best Supporting Actress for portraying Lee Krasner, Pollock's wife. Ed Harris received an Academy Award nomination
for Best Actor for his portrayal of Pollock. The film was a long-term personal project for Harris based on his previous reading of Pollock's biography.Ed
Harris’s father had noticed that he resembled Pollock.
</item 9>

<item 10>
Colt Walker
The 1847 Colt Walker was the largest and most powerful black powder repeating handgun ever made. It was created in the mid-1840s in a collaboration between
Texas Ranger Captain Samuel Hamilton Walker (1817 -- 47) and American firearms inventor Samuel Colt (1814 -- 62), building upon the earlier Colt Paterson
design. Walker wanted a handgun that was extremely powerful at close range.
</item 10>
=== END ITEM id=d90f3e3927ab84fe ===

=== ITEM id=b4f8525749c802c0 ===
Gold sentences and facts:
Sentence 0: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 0.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 0.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 0.2: Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
Sentence 1: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to protect them from an invasion by the Siamese army in 1827.
  Fact 1.0: That Dam (Lao ທາດດຳ) means Black Stupa.
  Fact 1.1: That Dam is a large stupa located in Vientiane, Laos.
  Fact 1.2: Many Laotians believe That Dam is inhabited by a seven-headed nāga.
  Fact 1.3: The seven-headed nāga is believed to have tried to protect Laotians from an invasion by the Siamese army in 1827.
Sentence 2: There are many Hokkien speakers among overseas Chinese in Southeast Asia as well as in the United States. Many ethnic Han Chinese emigrants to the region were Hoklo from southern Fujian, and brought the language to what is now Burma (Myanmar), Indonesia (the former Dutch East Indies) and present day Malaysia and Singapore (formerly Malaya and the British Straits Settlements). Many of the Hokkien dialects of this region are highly similar to Taiwanese and Amoy. Hokkien is reportedly the native language of up to 98.5% of the Chinese Filipino in the Philippines, among which is known locally as Lan-nang or Lán-lâng-oē ("Our people’s language"). Hokkien speakers form the largest group of Chinese in Singapore, Malaysia and Indonesia.[citation needed]
  Fact 2.0: There are many Hokkien speakers among overseas Chinese in Southeast Asia.
  Fact 2.1: There are many Hokkien speakers among overseas Chinese in the United States.
  Fact 2.2: Many ethnic Han Chinese emigrants to the region were Hoklo from southern Fujian.
  Fact 2.3: The Hoklo emigrants brought the Hokkien language to what is now Burma (Myanmar).
  Fact 2.4: The Hoklo emigrants brought the Hokkien language to Indonesia (the former Dutch East Indies).
  Fact 2.5: The Hoklo emigrants brought the Hokkien language to present day Malaysia and Singapore (formerly Malaya and the British Straits Settlements).
  Fact 2.6: Many of the Hokkien dialects of this region are highly similar to Taiwanese and Amoy.
  Fact 2.7: Hokkien is reportedly the native language of up to 98.5% of the Chinese Filipino in the Philippines.
  Fact 2.8: Among the Chinese Filipino, Hokkien is known locally as Lan-nang or Lán-lâng-oē, meaning 'Our people's language'.
  Fact 2.9: Hokkien speakers form the largest group of Chinese in Singapore, Malaysia and Indonesia.
Sentence 3: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 3.0: Myanmar is also known as Burma.
  Fact 3.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 3.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 3.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 3.4: Myanmar lies to the southeast of the Himalayas.
  Fact 3.5: The Bay of Bengal is to the west of Myanmar.
  Fact 3.6: The Andaman Sea is to the south of Myanmar.
  Fact 3.7: Myanmar is strategically located near major Indian Ocean shipping lanes.

Retrieved items:
<item 1>
Hokkien
Xiamen dialect, sometimes known as Amoy, is the main dialect spoken in the Chinese city of Xiamen and its surrounding regions of Tong'an and Xiang'an, both of
which are now included in the Greater Xiamen area. This dialect developed in the late Ming dynasty when Xiamen was increasingly taking over Quanzhou's position
as the main port of trade in southeastern China. Quanzhou traders began travelling southwards to Xiamen to carry on their businesses while Zhangzhou peasants
began traveling northwards to Xiamen in search of job opportunities. It is at this time when a need for a common language arose. The Quanzhou and Zhangzhou
varieties are similar in many ways (as can be seen from the common place of Henan Luoyang where they originated), but due to differences in accents,
communication can be a problem. Quanzhou businessmen considered their speech to be the prestige accent and considered Zhangzhou's to be a village dialect. Over
the centuries, dialect leveling occurred and the two speeches mixed to produce the Amoy dialect.
</item 1>

<item 2>
Hokkien
There are many Hokkien speakers among overseas Chinese in Southeast Asia as well as in the United States. Many ethnic Han Chinese emigrants to the region were
Hoklo from southern Fujian, and brought the language to what is now Burma (Myanmar), Indonesia (the former Dutch East Indies) and present day Malaysia and
Singapore (formerly Malaya and the British Straits Settlements). Many of the Hokkien dialects of this region are highly similar to Taiwanese and Amoy. Hokkien
is reportedly the native language of up to 98.5% of the Chinese Filipino in the Philippines, among which is known locally as Lan-nang or Lán-lâng-oē ("Our
people’s language"). Hokkien speakers form the largest group of Chinese in Singapore, Malaysia and Indonesia.[citation needed]
</item 2>

<item 3>
Beijing dialect
The Beijing dialect (simplified Chinese: 北京话; traditional Chinese: 北京話; pinyin: Běijīnghuà), also known as Pekingese, is the prestige dialect of Mandarin spoken
in the urban area of Beijing, China. It is the phonological basis of Standard Chinese, which is the official language in the People's Republic of China and
Republic of China and one of the official languages in Singapore.
</item 3>

<item 4>
Huang (surname)
Huang or Hwang or Hoang Chinese character representing Huang Romanization Huáng (Mandarin) Hwang (Korean) Huỳnh or Hoàng (Vietnamese) Oey or Ung (Hokkien and
Teochew) Uy (Hokkien: Philippines) Ooi or Hûin (Hakka) Waan (Shanghainese) Wong (Cantonese) Wee (Hainanese) OENG or EUNG (Cambodia) Language (s) Chinese Origin
Region of origin China Meaning Huang Kingdom or Yellow
</item 4>

<item 5>
Hokkien
In 677 (during the reign of Emperor Gaozong), Chen Zheng (陳政), together with his son Chen Yuanguang (陳元光), led a military expedition to pacify the rebellion in
Fujian. They settled in Zhangzhou and brought the Middle Chinese phonology of northern China during the 7th century into Zhangzhou; In 885, (during the reign of
Emperor Xizong of Tang), the two brothers Wang Chao (王潮) and Wang Shenzhi (王審知), led a military expedition force to pacify the Huang Chao rebellion. They
brought the Middle Chinese phonology commonly spoken in Northern China into Zhangzhou. These two waves of migrations from the north generally brought the
language of northern Middle Chinese into the Fujian region. This then gradually evolved into the Zhangzhou dialect.
</item 5>

<item 6>
Hokkien
Hokkien /hɒˈkiɛn/ (traditional Chinese: 福建話; simplified Chinese: 福建话; pinyin: Fújiànhuà; Pe̍h-ōe-jī: Hok-kiàn oē) or Quanzhang (Quanzhou–Zhangzhou /
Chinchew–Changchew; BP: Zuánziū–Ziāngziū) is a group of mutually intelligible Min Nan Chinese dialects spoken throughout Southeast Asia, Taiwan, and by many
other overseas Chinese. Hokkien originated from a dialect in southern Fujian. It is closely related to the Teochew, though mutual comprehension is difficult,
and is somewhat more distantly related to Hainanese. Besides Hokkien, there are also other Min and Hakka dialects in Fujian province, most of which are not
mutually intelligible with Hokkien.
</item 6>

<item 7>
Zhejiang
Zhejiang is mountainous and has therefore fostered the development of many distinct local cultures. Linguistically speaking, Zhejiang is extremely diverse. Most
inhabitants of Zhejiang speak Wu, but the Wu dialects are very diverse, especially in the south, where one valley may speak a dialect completely unintelligible
to the next valley a few kilometers away. Other varieties of Chinese are spoken as well, mostly along the borders; Mandarin and Huizhou dialects are spoken on
the border with Anhui, while Min dialects are spoken on the border with Fujian. (See Hangzhou dialect, Shaoxing dialect, Ningbo dialect, Wenzhou dialect,
Taizhou dialect, Jinhua dialect, and Quzhou dialect for more information).
</item 7>

<item 8>
Hokkien
Quite a few words from the variety of Old Chinese spoken in the state of Wu (where the ancestral language of Min and Wu dialect families originated and which
was likely influenced by the Chinese spoken in the state of Chu which itself was not founded by Chinese speakers),[citation needed] and later words from Middle
Chinese as well, have retained the original meanings in Hokkien, while many of their counterparts in Mandarin Chinese have either fallen out of daily use, have
been substituted with other words (some of which are borrowed from other languages while others are new developments), or have developed newer meanings. The
same may be said of Hokkien as well, since some lexical meaning evolved in step with Mandarin while others are wholly innovative developments.
</item 8>

<item 9>
Hokkien
In the 1990s, marked by the liberalization of language development and mother tongue movement in Taiwan, Taiwanese Hokkien had undergone a fast pace in its
development. In 1993, Taiwan became the first region in the world to implement the teaching of Taiwanese Hokkien in Taiwanese schools. In 2001, the local
Taiwanese language program was further extended to all schools in Taiwan, and Taiwanese Hokkien became one of the compulsory local Taiwanese languages to be
learned in schools. The mother tongue movement in Taiwan even influenced Xiamen (Amoy) to the point that in 2010, Xiamen also began to implement the teaching of
Hokkien dialect in its schools. In 2007, the Ministry of Education in Taiwan also completed the standardization of Chinese characters used for writing Hokkien
and developed Tai-lo as the standard Hokkien pronunciation and romanization guide. A number of universities in Taiwan also offer Hokkien degree courses for
training Hokkien-fluent talents to work for the Hokkien media industry and education. Taiwan also has its own Hokkien literary and cultural circles whereby
Hokkien poets and writers compose poetry or literature in Hokkien on a regular basis.
</item 9>

<item 10>
That Dam
That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to
protect them from an invasion by the Siamese army in 1827.
</item 10>
=== END ITEM id=b4f8525749c802c0 ===

=== ITEM id=b56788db7989ff93 ===
Gold sentences and facts:
Sentence 0: At the University of Arizona, where records have been kept since 1894, the record maximum temperature was 115 °F (46 °C) on June 19, 1960, and July 28, 1995, and the record minimum temperature was 6 °F (−14 °C) on January 7, 1913. There are an average of 150.1 days annually with highs of 90 °F (32 °C) or higher and an average of 26.4 days with lows reaching or below the freezing mark. Average annual precipitation is 11.15 in (283 mm). There is an average of 49 days with measurable precipitation. The wettest year was 1905 with 24.17 in (614 mm) and the driest year was 1924 with 5.07 in (129 mm). The most precipitation in one month was 7.56 in (192 mm) in July 1984. The most precipitation in 24 hours was 4.16 in (106 mm) on October 1, 1983. Annual snowfall averages 0.7 in (1.8 cm). The most snow in one year was 7.2 in (18 cm) in 1987. The most snow in one month was 6.0 in (15 cm) in January 1898 and March 1922.
  Fact 0.0: The University of Arizona has kept weather records since 1894.
  Fact 0.1: The record maximum temperature at the University of Arizona was 115 °F (46 °C), set on June 19, 1960, and on July 28, 1995.
  Fact 0.2: The record minimum temperature at the University of Arizona was 6 °F (−14 °C), set on January 7, 1913.
  Fact 0.3: The University of Arizona averages 150.1 days annually with highs of 90 °F (32 °C) or higher.
  Fact 0.4: The University of Arizona averages 26.4 days annually with lows reaching or below the freezing mark.
  Fact 0.5: Average annual precipitation at the University of Arizona is 11.15 in (283 mm).
  Fact 0.6: The University of Arizona averages 49 days with measurable precipitation.
  Fact 0.7: The wettest year at the University of Arizona was 1905, with 24.17 in (614 mm).
  Fact 0.8: The driest year at the University of Arizona was 1924, with 5.07 in (129 mm).
  Fact 0.9: The most precipitation in one month at the University of Arizona was 7.56 in (192 mm), in July 1984.
  Fact 0.10: The most precipitation in 24 hours at the University of Arizona was 4.16 in (106 mm), on October 1, 1983.
  Fact 0.11: Annual snowfall at the University of Arizona averages 0.7 in (1.8 cm).
  Fact 0.12: The most snow in one year at the University of Arizona was 7.2 in (18 cm), in 1987.
  Fact 0.13: The most snow in one month at the University of Arizona was 6.0 in (15 cm), in January 1898 and in March 1922.
Sentence 1: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 1.0: Pima County Natural Resources, Parks and Recreation is an agency within Pima County, Arizona.
  Fact 1.1: Pima County Natural Resources, Parks and Recreation manages the natural resources, parks, and recreation offerings within Pima County.
  Fact 1.2: The natural resources, parks, and recreation offerings managed by Pima County Natural Resources, Parks and Recreation include those in Tucson, AZ.
Sentence 2: Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
  Fact 2.0: Summit is a census-designated place (CDP) in Pima County, Arizona, United States.
  Fact 2.1: The population of Summit was 3,702 at the 2000 census.

Retrieved items:
<item 1>
Somerset
The people of Somerset are mentioned in the Anglo-Saxon Chronicle's entry for AD 845, in the inflected form "Sumursætum", and the county is recorded in the
entry for 1015 using the same name. The archaic name Somersetshire was mentioned in the Chronicle's entry for 878. Although "Somersetshire" was in common use as
an alternative name for the county, it went out of fashion in the late 19th century, and is no longer used possibly due to the adoption of "Somerset" as the
county's official name after the establishment of the county council in 1889. As with other counties not ending in "shire," the suffix was superfluous, as there
was no need to differentiate between the county and a town within it.
</item 1>

<item 2>
Philadelphia
The January daily average is 33.0 °F (0.6 °C), though, in a normal winter, the temperature frequently rises to 50 °F (10 °C) during thaws and dips to 10 °F (−12
°C) for 2 or 3 nights. July averages 78.1 °F (25.6 °C), although heat waves accompanied by high humidity and heat indices are frequent; highs reach or exceed 90
°F (32 °C) on 27 days of the year. The average window for freezing temperatures is November 6 thru April 2, allowing a growing season of 217 days. Early fall
and late winter are generally dry; February's average of 2.64 inches (67 mm) makes it the area's driest month. The dewpoint in the summer averages between 59.1
°F (15 °C) to 64.5 °F (18 °C).
</item 2>

<item 3>
Tucson, Arizona
At the University of Arizona, where records have been kept since 1894, the record maximum temperature was 115 °F (46 °C) on June 19, 1960, and July 28, 1995,
and the record minimum temperature was 6 °F (−14 °C) on January 7, 1913. There are an average of 150.1 days annually with highs of 90 °F (32 °C) or higher and
an average of 26.4 days with lows reaching or below the freezing mark. Average annual precipitation is 11.15 in (283 mm). There is an average of 49 days with
measurable precipitation. The wettest year was 1905 with 24.17 in (614 mm) and the driest year was 1924 with 5.07 in (129 mm). The most precipitation in one
month was 7.56 in (192 mm) in July 1984. The most precipitation in 24 hours was 4.16 in (106 mm) on October 1, 1983. Annual snowfall averages 0.7 in (1.8 cm).
</item 3>

<item 4>
New York City
Winters are cold and damp, and prevailing wind patterns that blow offshore minimize the moderating effects of the Atlantic Ocean; yet the Atlantic and the
partial shielding from colder air by the Appalachians keep the city warmer in the winter than inland North American cities at similar or lesser latitudes such
as Pittsburgh, Cincinnati, and Indianapolis. The daily mean temperature in January, the area's coldest month, is 32.6 °F (0.3 °C); however, temperatures usually
drop to 10 °F (−12 °C) several times per winter, and reach 50 °F (10 °C) several days each winter month. Spring and autumn are unpredictable and can range from
chilly to warm, although they are usually mild with low humidity. Summers are typically warm to hot and humid, with a daily mean temperature of 76.5 °F (24.7
°C) in July and an average humidity level of 72%. Nighttime conditions are often exacerbated by the urban heat island phenomenon, while daytime temperatures
exceed 90 °F (32 °C) on average of 17 days each summer and in some years exceed 100 °F (38 °C).
</item 4>

<item 5>
Atlantic City, New Jersey
Summers are typically warm and humid with a July daily average of 75.6 °F (24.2 °C). During this time, the city gets a sea breeze off the ocean that often makes
daytime temperatures much cooler than inland areas, making Atlantic City a prime place for beating the summer heat from June through September. Average highs
even just a few miles west of Atlantic City exceed 85 °F (29 °C) in July. Near the coast, temperatures reach or exceed 90 °F (32 °C) on an average of only 6.8
days a year, but this reaches 21 days at nearby Atlantic City Int'l.[a] Winters are cool, with January averaging 35.5 °F (2 °C). Spring and autumn are erratic,
although they are usually mild with low humidity. The average window for freezing temperatures is November 20 to March 25, allowing a growing season of 239
days. Extreme temperatures range from −9 °F (−23 °C) on February 9, 1934 to 104 °F (40 °C) on August 7, 1918.[b]
</item 5>

<item 6>
Summit, Arizona
Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
</item 6>

<item 7>
Plymouth
Rainfall tends to be associated with Atlantic depressions or with convection. The Atlantic depressions are more vigorous in autumn and winter and most of the
rain which falls in those seasons in the south-west is from this source. Average annual rainfall is around 980 millimetres (39 in). November to March have the
highest mean wind speeds, with June to August having the lightest winds. The predominant wind direction is from the south-west.
</item 7>

<item 8>
New York City
In the warmer months, the dew point, a measure of atmospheric moisture, ranges from 57.3 °F (14.1 °C) in June to 62.0 °F (16.7 °C) in August. Extreme
temperatures have ranged from −15 °F (−26 °C), recorded on February 9, 1934, up to 106 °F (41 °C) on July 9, 1936.
</item 8>

<item 9>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 9>

<item 10>
Climate of Oregon
The Pacific Ocean, the moisture - laden air above it, and the storms moving from it over the Oregon coast, are major factors in the state's precipitation
patterns. As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply, cools, and loses moisture through condensation, which
produces heavy rain. The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in these coastal mountains. At lower
elevations along the coast, orographic precipitation is less intense but still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
</item 10>
=== END ITEM id=b56788db7989ff93 ===

=== ITEM id=3de97d1744d46e7c ===
Gold sentences and facts:
Sentence 0: Pan-Slavism, a movement which came into prominence in the mid-19th century, emphasized the common heritage and unity of all the Slavic peoples. The main focus was in the Balkans where the South Slavs had been ruled for centuries by other empires: the Byzantine Empire, Austria-Hungary, the Ottoman Empire, and Venice. The Russian Empire used Pan-Slavism as a political tool; as did the Soviet Union, which gained political-military influence and control over most Slavic-majority nations between 1945 and 1948 and retained a hegemonic role until the period 1989–1991.
  Fact 0.0: Pan-Slavism is a movement that came into prominence in the mid-19th century.
  Fact 0.1: Pan-Slavism emphasized the common heritage and unity of all the Slavic peoples.
  Fact 0.2: The main focus of Pan-Slavism was in the Balkans.
  Fact 0.3: The South Slavs had been ruled for centuries by other empires: the Byzantine Empire, Austria-Hungary, the Ottoman Empire, and Venice.
  Fact 0.4: The Russian Empire used Pan-Slavism as a political tool.
  Fact 0.5: The Soviet Union used Pan-Slavism as a political tool.
  Fact 0.6: The Soviet Union gained political-military influence and control over most Slavic-majority nations between 1945 and 1948.
  Fact 0.7: The Soviet Union retained a hegemonic role until the period 1989–1991.
Sentence 1: The Franco-Prussian War or Franco-German War (German: Deutsch-Französischer Krieg, lit. German-French War, French: Guerre franco-allemande, lit. Franco-German War), often referred to in France as the War of 1870 (19 July 1870 – 10 May 1871), was a conflict between the Second French Empire and the German states of the North German Confederation led by the Kingdom of Prussia. The conflict was caused by Prussian ambitions to extend German unification. Some historians argue that the Prussian chancellor Otto von Bismarck planned to provoke a French attack in order to draw the southern German states—Baden, Württemberg, Bavaria and Hesse-Darmstadt—into an alliance with the North German Confederation dominated by Prussia, while others contend that Bismarck did not plan anything and merely exploited the circumstances as they unfolded.
  Fact 1.0: The Franco-Prussian War was also called the Franco-German War.
  Fact 1.1: The Franco-Prussian War is often referred to in France as the War of 1870.
  Fact 1.2: The Franco-Prussian War lasted from 19 July 1870 to 10 May 1871.
  Fact 1.3: The Franco-Prussian War was a conflict between the Second French Empire and the German states of the North German Confederation led by the Kingdom of Prussia.
  Fact 1.4: The Franco-Prussian War was caused by Prussian ambitions to extend German unification.
  Fact 1.5: Some historians argue that Prussian chancellor Otto von Bismarck planned to provoke a French attack in order to draw the southern German states into an alliance with the North German Confederation dominated by Prussia.
  Fact 1.6: The southern German states in question were Baden, Württemberg, Bavaria and Hesse-Darmstadt.
  Fact 1.7: Other historians contend that Bismarck did not plan anything and merely exploited the circumstances as they unfolded.
Sentence 2: Poland's nobility were also more numerous than those of all other European countries, constituting some 10–12% of the total population of historic Polish–Lithuanian Commonwealth also some 10–12% among ethnic Poles on ethnic Polish lands (part of Commonwealth), but up to 25% of all Poles worldwide (szlachta could dispose more of resources to travels and/or conquering), while in some poorer regions (e.g., Mazowsze, the area centred on Warsaw) nearly 30%. However, according to  szlachta comprised around 8% of the total population in 1791 (up from 6.6% in the 16th century), and no more than 16% of the Roman Catholic (mostly ethnically Polish) population. It should be noted, though, that Polish szlachta usually incorporated most local nobility from the areas that were absorbed by Poland–Lithuania (Ruthenian boyars, Livonian nobles, etc.) By contrast, the nobilities of other European countries, except for Spain, amounted to a mere 1–3%, however the era of sovereign rules of Polish nobility ended earlier than in other countries (excluding France) yet in 1795 (see: Partitions of Poland), since then their legitimation and future fate depended on legislature and procedures of Russian Empire, Kingdom of Prussia or Habsburg Monarchy. Gradually their privileges were under further limitations to be completely dissolved by March Constitution of Poland in 1921.
  Fact 2.0: Poland's nobility were more numerous than those of all other European countries.
  Fact 2.1: Poland's nobility constituted some 10–12% of the total population of the historic Polish–Lithuanian Commonwealth.
  Fact 2.2: Among ethnic Poles on ethnic Polish lands (part of the Commonwealth), the nobility constituted some 10–12%.
  Fact 2.3: Up to 25% of all Poles worldwide were nobility.
  Fact 2.4: Szlachta could dispose of more resources for travels and/or conquering.
  Fact 2.5: In some poorer regions, such as Mazowsze (the area centred on Warsaw), nearly 30% were nobility.
  Fact 2.6: Szlachta comprised around 8% of the total population in 1791.
  Fact 2.7: Szlachta comprised 6.6% of the total population in the 16th century.
  Fact 2.8: Szlachta comprised no more than 16% of the Roman Catholic (mostly ethnically Polish) population.
  Fact 2.9: Polish szlachta usually incorporated most local nobility from the areas absorbed by Poland–Lithuania, such as Ruthenian boyars and Livonian nobles.
  Fact 2.10: The nobilities of other European countries, except for Spain, amounted to a mere 1–3%.
  Fact 2.11: The era of sovereign rule of Polish nobility ended earlier than in other countries (excluding France), in 1795.
  Fact 2.12: After 1795, the legitimation and future fate of Polish nobility depended on the legislature and procedures of the Russian Empire, Kingdom of Prussia or Habsburg Monarchy.
  Fact 2.13: Polish nobility's privileges were gradually further limited and were completely dissolved by the March Constitution of Poland in 1921.

Retrieved items:
<item 1>
Graph query row:
entity: Habsburg Monarchy
relationship: RELATED_TO
related: Szlachta
detail: None
</item 1>

<item 2>
Szlachta
By contrast, the nobilities of other European countries, except for Spain, amounted to a mere 1–3%, however the era of sovereign rules of Polish nobility ended
earlier than in other countries (excluding France) yet in 1795 (see: Partitions of Poland), since then their legitimation and future fate depended on
legislature and procedures of Russian Empire, Kingdom of Prussia or Habsburg Monarchy. Gradually their privileges were under further limitations to be
completely dissolved by March Constitution of Poland in 1921.
</item 2>

<item 3>
Szlachta
The Polish nobility enjoyed many rights that were not available to the noble classes of other countries and, typically, each new monarch conceded them further
privileges. Those privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth. Despite having a king, Poland was called the
nobility's Commonwealth because the king was elected by all interested members of hereditary nobility and Poland was considered to be the property of this
class, not of the king or the ruling dynasty. This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal
dynasty (first the Piasts, then the Jagiellons), and the selection by the nobility of the Polish king from among the dynasty's female-line descendants.
</item 3>

<item 4>
Szlachta
The sovereignty of szlachta was ended in 1795 by Partitions of Poland, and until 1918 their legal status was dependent on policies of the Russian Empire, the
Kingdom of Prussia or the Habsburg Monarchy.
</item 4>

<item 5>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 5>

<item 6>
Germans
By the 1860s the Kingdom of Prussia and the Austrian Empire were the two most powerful nations dominated by German-speaking elites. Both sought to expand their
influence and territory. The Austrian Empire – like the Holy Roman Empire – was a multi-ethnic state, but German-speaking people there did not have an absolute
numerical majority; the creation of the Austro-Hungarian Empire was one result of the growing nationalism of other ethnicities especially the Hungarians.
Prussia under Otto von Bismarck would ride on the coat-tails of nationalism to unite all of modern-day Germany. The German Empire ("Second Reich") was created
in 1871 following the proclamation of Wilhelm I as head of a union of German-speaking states, while disregarding millions of its non-German subjects who desired
self-determination from German rule.
</item 6>

<item 7>
Modern history
The Franco-Prussian War was a conflict between France and Prussia, while Prussia was backed up by the North German Confederation, of which it was a member, and
the South German states of Baden, Württemberg and Bavaria. The complete Prussian and German victory brought about the final unification of Germany under King
Wilhelm I of Prussia. It also marked the downfall of Napoleon III and the end of the Second French Empire, which was replaced by the Third Republic. As part of
the settlement, almost all of the territory of Alsace-Lorraine was taken by Prussia to become a part of Germany, which it would retain until the end of World
War I.
</item 7>

<item 8>
Germans
In 1866, the feud between Austria and Prussia finally came to a head. There were several reasons behind this war. As German nationalism grew strongly inside the
German Confederation and neither could decide on how Germany was going to be unified into a nation-state. The Austrians favoured the Greater Germany unification
but were not willing to give up any of the non-German-speaking land inside of the Austrian Empire and take second place to Prussia. The Prussians however wanted
to unify Germany as Little Germany primarily by the Kingdom of Prussia, whilst excluding Austria. In the final battle of the German war (Battle of Königgrätz)
the Prussians successfully defeated the Austrians and succeeded in creating the North German Confederation.
</item 8>

<item 9>
Szlachta
During the Partitions of Poland from 1772 to 1795, its members began to lose these legal privileges and social status. From that point until 1918, the legal
status of the nobility was essentially dependent upon the policies of the three partitioning powers: the Russian Empire, the Kingdom of Prussia, and the
Habsburg Monarchy. The legal privileges of the szlachta were legally abolished in the Second Polish Republic by the March Constitution of 1921.
</item 9>

<item 10>
Germans
In 1870, after France attacked Prussia, Prussia and its new allies in Southern Germany (among them Bavaria) were victorious in the Franco-Prussian War. It
created the German Empire in 1871 as a German nation-state, effectively excluding the multi-ethnic Austrian Habsburg monarchy and Liechtenstein. Integrating the
Austrians nevertheless remained a strong desire for many people of Germany and Austria, especially among the liberals, the social democrats and also the
Catholics who were a minority within the Protestant Germany.
</item 10>
=== END ITEM id=3de97d1744d46e7c ===
