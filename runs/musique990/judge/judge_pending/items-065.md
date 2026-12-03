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

This file has 1 items.

=== ITEM id=af80fd4478c0f100 ===
Gold sentences and facts:
Sentence 0: Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup 1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final 27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
  Fact 0.0: On 5 November 1887 at Wellington Road, Aston Villa (home) scored 4-0 in the FA Cup 2nd Round
  Fact 0.1: On 23 March 1901 at Muntz Street, Small Heath (home) drew 0-0 with Aston Villa in the FA Cup Quarter Final
  Fact 0.2: On 27 March 1901 at Villa Park, Aston Villa (home) won 1-0 in the FA Cup Quarter Final replay
  Fact 0.3: On 23 May 1963 at St Andrew's, Birmingham City (home) won 3-1 in the League Cup Final 1st leg with an attendance of 31,850
  Fact 0.4: On 27 May 1963 at Villa Park, Aston Villa (home) drew 0-0 in the League Cup Final 2nd leg with an attendance of 37,921
  Fact 0.5: On 27 September 1988 at St Andrew's, Birmingham City (home) lost 0-2 to Aston Villa in the League Cup 2nd Round 1st leg
  Fact 0.6: On 12 October 1988 at Villa Park, Aston Villa (home) won 5-0 in the League Cup 2nd Round 2nd leg
  Fact 0.7: On 9 November 1988 at Villa Park, Aston Villa (home) won 6-0 in the Full Members Cup 1st Round with an attendance of 8,324
  Fact 0.8: On 21 September 1993 at St Andrew's, Birmingham City (home) lost 0-1 to Aston Villa in the League Cup 2nd Round 1st leg with an attendance of 27,815
  Fact 0.9: On 6 October 1993 at Villa Park, Aston Villa (home) won 1-0 in the League Cup 2nd Round 2nd leg with an attendance of 35,856
  Fact 0.10: On 1 December 2010 at St Andrew's, Birmingham City (home) won 2-1 in the League Cup Quarter Final with an attendance of 27,679
  Fact 0.11: On 22 September 2015 at Villa Park, Aston Villa (home) won 1-0 in the League Cup 3rd Round with an attendance of 34,442
Sentence 1: Pearce began his football career with Birmingham City, but never played for their first team. He spent time on loan at Notts County, with whom he made his debut in the English Football League, Port Vale, Scunthorpe United and Peterborough United before leaving Birmingham permanently for Huddersfield Town in 2010. He returned to Notts County later that year, and had a spell on loan at Barnet in 2012 before signing for Torquay United in 2013. He spent two seasons with Torquay, moving on to Mansfield Town in 2015.
  Fact 1.0: Pearce began his football career with Birmingham City
  Fact 1.1: Pearce never played for Birmingham City's first team
  Fact 1.2: Pearce spent time on loan at Notts County
  Fact 1.3: Pearce made his debut in the English Football League with Notts County
  Fact 1.4: Pearce spent time at Port Vale
  Fact 1.5: Pearce spent time at Scunthorpe United
  Fact 1.6: Pearce spent time at Peterborough United
  Fact 1.7: Pearce left Birmingham City permanently for Huddersfield Town in 2010
  Fact 1.8: Pearce returned to Notts County later in 2010
  Fact 1.9: Pearce had a spell on loan at Barnet in 2012
  Fact 1.10: Pearce signed for Torquay United in 2013
  Fact 1.11: Pearce spent two seasons with Torquay United
  Fact 1.12: Pearce moved on to Mansfield Town in 2015
Sentence 2: The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened a silversmith's business after his retirement from the game.
  Fact 2.0: The Trophy was stolen from a display in the shop window of W. Shillcock in Newton Row, Birmingham
  Fact 2.1: W. Shillcock is a football fitter
  Fact 2.2: The Trophy was stolen after the Final
  Fact 2.3: The Trophy was never recovered despite a £10 reward
  Fact 2.4: According to the Police, the Trophy was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning
  Fact 2.5: Cash from a drawer was taken along with the Trophy
  Fact 2.6: The cup was replaced by a copy of the original
  Fact 2.7: The copy was made by Howard Vaughton
  Fact 2.8: Howard Vaughton is the former Aston Villa player
  Fact 2.9: Howard Vaughton is an England international
  Fact 2.10: Howard Vaughton opened a silversmith's business after his retirement from the game

Retrieved items:
<item 1>
Everton F.C.
The club also owned and operated a professional basketball team, by the name of Everton Tigers, who compete in the elite British Basketball League. The team was
launched in the summer of 2007 as part of the clubs' Community programme, and play their home games at the Greenbank Sports Academy. The team was an amalgam of
the Toxteth Tigers community youth programme which started in 1968. The team quickly became one of the most successful in the league winning the BBL Cup in 2009
and the play-offs in 2010. However Everton withdrew funding before the 2010–11 season and the team was re launched as the Mersey Tigers.
</item 1>

<item 2>
Manchester United F.C. in European football
After their Champions League wins in 1999 and 2008, Manchester United also competed as UEFA's representatives at the 2000 FIFA Club World Championship and the
2008 FIFA Club World Cup. They were knocked out of the 2000 tournament at the group stage, but went on to win the 2008 competition, becoming the first English
side to do so.
</item 2>

<item 3>
1864 Open Championship
The 1864 Open Championship was the fifth Open Championship and was held on 16 September at Prestwick Golf Club. Tom Morris, Sr. won the championship for the
third time, by two shots from Andrew Strath. There were sixteen competitors.
</item 3>

<item 4>
Steve Karrys
Stelio William Karrys (June 20, 1924 – July 12, 1997) was a Canadian football player who played for the Toronto Argonauts and Ottawa Rough Riders. He won the
Grey Cup with Toronto in 1945, 1946, and 1952. He also attended and played football at the University of Toronto. He worked in his family business, Karrys
Brothers Corp., a tobacco and convenience-distribution business started by his father. He died in 1997.
</item 4>

<item 5>
Gareth Southgate
He won the League Cup with both Aston Villa and Middlesbrough (in 1995 -- 96 and 2003 -- 04 respectively), and captained Crystal Palace to win the First
Division championship in 1993 -- 94. He also played in the 2000 FA Cup Final for Villa and the 2006 UEFA Cup Final for Middlesbrough. Internationally, Southgate
made 57 appearances for the England national team between 1995 and 2004, featuring in the 1998 FIFA World Cup and both the 1996 and 2000 European Championships.
His playing career ended in May 2006 at the age of 35, and after more than 500 league appearances.
</item 5>

<item 6>
Singapore FA Cup
After the Singapore Cup and League Cup, the Singapore FA Cup is the next major cup competition in Singapore. For a number of years, the FA Cup was solely
restricted to NFL Clubs. In 2006, S.League clubs were once again allowed in the competition, but were only permitted to field their developmental Prime League
teams. The team matchups were drawn out of a hat against one another for the initial 2006 and 2007 seasons before being seeded into two groups after 2008.
</item 6>

<item 7>
Chicago Cubs
In 1935 the Cubs claimed the pennant in thrilling fashion, winning a record 21 games in a row in September. The '38 club saw Dizzy Dean lead the team's pitching
staff and provided a historic moment when they won a crucial late-season game at Wrigley Field over the Pittsburgh Pirates with a walk-off home run by Gabby
Hartnett, which became known in baseball lore as "The Homer in the Gloamin'".
</item 7>

<item 8>
George Hollis (footballer)
Born in Kenilworth, Warwickshire, Hollis deputised as Small Heath's goalkeeper for England international Chris Charsley, an amateur whose career in the
Birmingham City Police entailed his frequent absence from footballing duties. He made 49 appearances in all senior competitions, including 17 in Small Heath's
last season in the Football Alliance and 31 in their first two seasons in the Football League. In 1894, Hollis's amateur status was reinstated and he joined
Bournbrook F.C., retiring from the game in 1897.
</item 8>

<item 9>
Arsenal F.C.
For many years Arsenal's away colours were white shirts and either black or white shorts. In the 1969–70 season, Arsenal introduced an away kit of yellow shirts
with blue shorts. This kit was worn in the 1971 FA Cup Final as Arsenal beat Liverpool to secure the double for the first time in their history. Arsenal reached
the FA Cup final again the following year wearing the red and white home strip and were beaten by Leeds United. Arsenal then competed in three consecutive FA
Cup finals between 1978 and 1980 wearing their "lucky" yellow and blue strip, which remained the club's away strip until the release of a green and navy away
kit in 1982–83. The following season, Arsenal returned to the yellow and blue scheme, albeit with a darker shade of blue than before.
</item 9>

<item 10>
Manchester United F.C.
The club holds the record for most top - division titles (20) -- including a record 13 Premier League titles -- and FA Community Shields (21). It was also the
first English club to win the European Cup in 1968, and, as of 2017, is the only British club to have won the Club World Cup, in 2008. United also became the
sole British club to win the Intercontinental Cup, in 1999. The club's most recent trophy came in May 2017, with the 2016 -- 17 UEFA Europa League.
</item 10>

<item 11>
FC Barcelona
Barcelona is one of three founding members of the Primera División that have never been relegated from the top division, along with Athletic Bilbao and Real
Madrid. In 2009, Barcelona became the first Spanish club to win the continental treble consisting of La Liga, Copa del Rey, and the UEFA Champions League, and
also became the first football club to win six out of six competitions in a single year, completing the sextuple in also winning the Spanish Super Cup, UEFA
Super Cup and FIFA Club World Cup. In 2011, the club became European champions again and won five trophies. This Barcelona team, which reached a record six
consecutive Champions League semi-finals and won 14 trophies in just four years under Pep Guardiola, is considered by some in the sport to be the greatest team
of all time. In June 2015, Barcelona became the first European club in history to achieve the continental treble twice.
</item 11>

<item 12>
Preki
Louis Storm. He played two seasons in St. Louis before being bought by Everton manager Howard Kendall for GBP 100,000 in the summer of 1992 following a trial.
He made 53 appearances for the Blues, 28 of those as a substitute. In June 1994, Preki signed with the San Jose Grizzlies of the Continental Indoor Soccer
League where he rejoined Bob McNab from his Tacoma days. He played eight games, scoring sixteen goals, before returning to England in August 1994 to play for
Portsmouth. On July 5, 1995, the Grizzlies purchased Preki's contract from Portsmouth. He was the CISL's second leading scorer and league MVP.
</item 12>

<item 13>
Winston Foster
Born in South Yardley, Birmingham, Foster joined Birmingham City as a junior, making his first team debut at the age of 19 as a full back. For the next three
seasons he played occasionally for the first team either at full back or as Trevor Smith's deputy at centre-half, most notably in the first leg of the 1961
Inter-Cities Fairs Cup Final against A.S. Roma. When Smith sustained the injury that resulted in him leaving the club, Foster took over at centre half and kept
his place for another couple of seasons. He was used less frequently in his last two years at the club, and spent three months on loan at Crewe Alexandra before
making a permanent move to Plymouth Argyle where he ended his Football League career. He went on to play for Chelmsford City and Bromsgrove Rovers, and spent
one season as Bromsgrove's assistant manager.
</item 13>

<item 14>
Premier League records and statistics
Most points in a season: 95, Chelsea (2004 -- 05) Fewest points in a season: 11, Derby County (2007 -- 08) Most points in a season without winning the league:
89, Manchester United (2011 -- 12) Fewest points in a season while winning the league: 75, Manchester United (1996 -- 97) Most points in a season while being
relegated: 42 games: 49, Crystal Palace (1992 -- 93) 38 games: 42, West Ham United (2002 -- 03) Fewest points in a season while surviving relegation: 34, West
Bromwich Albion (2004 -- 05)
</item 14>

<item 15>
Premier League
Premier League Founded 20 February 1992; 26 years ago (1992 - 02 - 20) Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number
of teams 20 Level on pyramid Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA
Champions League UEFA Europa League Current champions Manchester City (3rd title) (2017 -- 18) Most championships Manchester United (13 titles) Most appearances
Gareth Barry (653) Top goalscorer Alan Shearer (260 goals) TV partners Sky Sports and BT Sport (live matches) Sky Sports and BBC (highlights) Website
premierleague.com 2018 -- 19 Premier League
</item 15>

<item 16>
Challenge Cup
Challenge Cup Current season or competition:: 2017 Challenge Cup Sport Rugby league Instituted 1896 Inaugural season 1896 -- 97 Number of teams 100 + Countries
England Wales Scotland France Canada Winners Hull (5th title) (2017) Most titles Wigan (19 titles) Website challenge cup Broadcast partner Sky Sports BBC
Related competition Super League Championship League 1 National Conference League
</item 16>

<item 17>
Wales at the FIFA World Cup
The FIFA World Cup is an international association football competition contested by the men's national teams of the members of Fédération Internationale de
Football Association (FIFA), the sport's global governing body. The championship has been contested every four years since the first tournament in 1930, except
in 1942 and 1946, due to World War II. The Wales national football team has entered every World Cup since the 1950 tournament, but to date has only qualified
for one World Cup, in 1958. On that occasion, they reached the quarter - finals before being eliminated by eventual winners Brazil.
</item 17>

<item 18>
Army–Navy Game
Army -- Navy Game Army Black Knights Navy Midshipmen Sport College football First meeting November 29, 1890 Latest meeting December 9, 2017 Next meeting
December 8, 2018 Statistics Meetings total 118 All - time record Navy leads 60 -- 51 -- 7 Longest win streak Navy, 14 (2002 -- 2015) Current win streak Army, 2
(2016 -- present)
</item 18>

<item 19>
2005 FA Cup Final
The 2005 FA Cup Final was a football match played between Arsenal and Manchester United on 21 May 2005 at the Millennium Stadium, Cardiff. It was the final
match of the 2004 -- 05 FA Cup, the 124th season of English football's primary cup competition, the FA Cup. Arsenal became the first team to win the FA Cup via
a penalty shoot - out, despite being outplayed throughout the game, after neither side managed to score in the initial 90 minutes or in 30 minutes of extra
time. The shoot - out finished 5 -- 4 to Arsenal, with Patrick Vieira scoring the winning penalty after Paul Scholes' shot was saved by Arsenal goalkeeper Jens
Lehmann.
</item 19>

<item 20>
John Veitch (footballer)
John Gould Veitch (19 July 1869 – 3 October 1914) was an English amateur footballer, who played for the Corinthian club in the 1890s. He made one appearance for
England playing at inside left in 1894, in which he scored a hat trick.
</item 20>

<item 21>
Premier League
Between the 1992–93 season and the 2012–13 season, Premier League clubs had won the UEFA Champions League four times (as well as supplying five of the
runners-up), behind Spain's La Liga with six wins, and Italy's Serie A with five wins, and ahead of, among others, Germany's Bundesliga with three wins (see
table here). The FIFA Club World Cup (or the FIFA Club World Championship, as it was originally called) has been won by Premier league clubs once (Manchester
United in 2008), and they have also been runners-up twice, behind Brazil's Brasileirão with four wins, and Spain's La Liga and Italy's Serie A with two wins
each (see table here).
</item 21>

<item 22>
1936 FA Cup Final
The 1936 FA Cup Final was a football match between Arsenal and Sheffield United on 25 April 1936 at Wembley. The showpiece match of English football's primary
cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the 61st Cup final, and the fourteenth at the national stadium.
</item 22>

<item 23>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 23>

<item 24>
1914 FA Cup Final
The 1914 FA Cup Final was a football match between Burnley and Liverpool on 25 April 1914 at Crystal Palace, London. It was the final match of the 1913–14 FA
Cup, the 43rd season of the country's primary cup competition, the Football Association Challenge Cup, better known as the FA Cup. Both teams were appearing in
their first final.
</item 24>

<item 25>
UEFA Champions League
First qualifying round: €220,000 Second qualifying round: €320,000 Losers third qualifying round: €420,000 Losers play - off round: €3,000,000 Winners play -
off round: €2,000,000 Base fee for group stage: €12,700,000 Group match victory: €1,500,000 Group match draw: €500,000 Round of 16: €6,000,000 Quarter - finals:
€6,500,000 Semi-finals: €7,500,000 Losing finalist: €11,000,000 Winning the Final: €15,500,000
</item 25>

<item 26>
2015–16 Leicester City F.C. season
Games played 43 (38 Premier League) (2 FA Cup) (3 League Cup) Games won 25 (23 Premier League) (0 FA Cup) (2 League Cup) Games drawn 12 (12 Premier League) (1
FA Cup) (1 League Cup) Games lost 4 (3 Premier League) (1 FA Cup) Goals scored 76 (67 Premier League) (2 FA Cup) (7 League Cup) Goals conceded 42 (35 Premier
League) (4 FA Cup) (3 League Cup) Goal difference + 34 (+ 32 Premier League) (- 2 FA Cup) (+ 4 League Cup) Clean sheets 14 (14 Premier League) Most appearances
42 Appearances (Marc Albrighton) Top scorer 24 Goals (Jamie Vardy) Winning Percentage Overall: 21 / 36 (58.33%)
</item 26>

<item 27>
Ray Snowball
Raymond Snowball (born 10 March 1932) is an English former amateur footballer who played as a goalkeeper in the Football League for Darlington. He is better
known for his achievements while playing for Crook Town, with whom he won three FA Amateur Cups, in 1959, 1962 and 1964.
</item 27>

<item 28>
2017–18 FA Cup
The draw for the quarter - finals took place on 17 February 2018 at 20: 00 GMT and was broadcast live on BT Sport, the BBC Sport website and app, and BBC Radio
5 Live. This round included one team from Level 3 still in the competition, Wigan Athletic, who were the lowest - ranked team in this round.
</item 28>

<item 29>
FA Cup
Chasetown, whilst playing at Level 8 of English football during the 2007–08 competition, are the lowest-ranked team to play in the Third Round Proper (final 64,
of 731 teams entered that season). Chasetown was then a member of the Southern League Division One Midlands (a lower level within the Southern Football League),
when they lost to Football League Championship (Level 2) team Cardiff City, the eventual FA Cup runners-up that year. Their success earned the lowly
organisation over £60,000 in prize money.
</item 29>

<item 30>
1968 FIBA Intercontinental Cup
The 1968 FIBA Intercontinental Cup was the 3rd edition of the FIBA Intercontinental Cup for men's basketball clubs. It took place at Palestra and Spectrum,
Philadelphia. From the FIBA European Champions Cup participated Real Madrid and Simmenthal Milano, from the South American Club Championship participated
Botafogo, and from the NABL participated the Akron Wingfoots.
</item 30>

<item 31>
Reece Conca
Reece Conca (born 12 August 1992) is a professional Australian rules footballer who plays for the Fremantle Football Club in the Australian Football League
(AFL). Drafted by the Richmond Football Club with the sixth overall pick in the 2010 AFL National Draft, Conca played 104 games across eight seasons with the
club before moving to Fremantle as a free agent ahead of the 2019 season.
</item 31>

<item 32>
Everton F.C.
Current manager, Roberto Martínez, is the fourteenth permanent holder of the position since it was established in 1939. There have also been four caretaker
managers, and before 1939 the team was selected by either the club secretary or by committee. The club's longest-serving manager has been Harry Catterick, who
was in charge of the team from 1961–73, taking in 594 first team matches. The Everton manager to win most domestic and international trophies is Howard Kendall,
who won two Division One championships, the 1984 FA Cup, the 1984 UEFA Cup Winners' Cup, and three Charity Shields.
</item 32>

<item 33>
Bill Massey (baseball)
William Henry Massey (1871–1940), was an American first baseman in Major League Baseball for the Cincinnati Reds. He played in 13 games for the 1894 Reds during
September, 1894. His minor league playing career lasted through 1909.
</item 33>

<item 34>
David Currie (footballer)
He joined Barnsley in 1988 and played 80 league games for them, scoring 30 goals. Currie joined Nottingham Forest in January 1990, and made his debut for them
on 3 February, although in August 1990 he moved again to join Oldham.
</item 34>

<item 35>
Preki
Born in Serbia, Preki played briefly for Red Star Belgrade in the old Yugoslav First League after coming from FK Čukarički Stankom where he played in their
youth team. In the summer of 1985, the Tacoma Stars head coach Bob McNab spotted Preki at an indoor tournament in Belgrade. McNab signed Preki. He played five
seasons for the Stars. During those years, he was a three-time First Team All Star, the 1988 and 1989 All Star Game MVP, led the league in assists in 1988 and
scoring in 1989 and was the 1989 MISL MVP. During the summer of 1989, Preki began to consider becoming a U.S. citizen and returning to the outdoor game in order
to make himself eligible for the U.S. national team. He played one season for Råslätts SK in Sweden in 1990. The Stars released Preki in July 1990 as part of a
salary reduction move. In August, he signed with the St. Louis Storm. He played two seasons in St.
</item 35>

<item 36>
1983 America's Cup
The 1983 America's Cup was the occasion of the first winning challenge to the New York Yacht Club, which had successfully defended the cup over a period of 132
years. An Australian syndicate representing the Royal Perth Yacht Club fielded the Australia II, skippered by John Bertrand, against defender Liberty, skippered
by Dennis Conner. Australia II won the match races to win the America's Cup, ending the longest winning streak in sporting history and ending U.S. domination of
the racing series.
</item 36>

<item 37>
William Wilkinson (footballer)
William H. Wilkinson was a footballer who made 29 appearances in the Football League playing for Rotherham Town and Lincoln City in the 1890s. A goalkeeper, he
also played non-league football for South Shore, Chatham and Gravesend United.
</item 37>

<item 38>
1985 FA Cup Final
Late in the second half, Kevin Moran of Manchester United was sent off for a professional foul on Peter Reid, who was clean through on goal. He became the first
player to be dismissed in an FA Cup Final. Television cameras revealed that he had gone for the ball, and not for Peter Reid in the offending tackle. He was
later presented with the winner's medal that had at first been withheld. Had Everton won the match they would have completed an unprecedented Treble of League,
FA Cup and European Cup Winners' Cup.
</item 38>

<item 39>
John Terry
Terry made his Chelsea debut on 28 October 1998 as a late substitute in a League Cup tie with Aston Villa; his first start came later that season in an FA Cup
third round match, a 2 -- 0 win over Oldham Athletic. He spent a brief period on loan with Nottingham Forest in 2000 to build up his first team experience and
was the subject of interest from both Forest manager David Platt and Huddersfield Town manager Steve Bruce.
</item 39>

<item 40>
History of Everton F.C.
Everton Football Club have a long and detailed history. The club's roots loosely lie with a Methodist New Connexion congregation who had a chapel on the corner
of Breckfield Road North and St. Domingo Vale in Everton, Liverpool. Initially formed as St. Domingo FC, named after the location of the chapel, the football
team was renamed Everton in 1878 after the district of Everton. Since then Everton have had a successful history winning the Cup Winners' Cup, the league title
nine times and the FA Cup five times. They are the only club to have played over 100 seasons in the top flight of English football, the 2014 -- 15 season being
their 112th.
</item 40>

<item 41>
Manchester United F.C.
Despite major signings, including Joe Jordan, Gordon McQueen, Gary Bailey, and Ray Wilkins, the team failed to achieve any significant results; they finished in
the top two in 1979–80 and lost to Arsenal in the 1979 FA Cup Final. Sexton was dismissed in 1981, even though the team won the last seven games under his
direction. He was replaced by Ron Atkinson, who immediately broke the British record transfer fee to sign Bryan Robson from West Bromwich Albion. Under
Atkinson, Manchester United won the FA Cup twice in three years – in 1983 and 1985. In 1985–86, after 13 wins and two draws in its first 15 matches, the club
was favourite to win the league, but finished in fourth place. The following season, with the club in danger of relegation by November, Atkinson was dismissed.
</item 41>

<item 42>
1951 FA Cup Final
The 1951 FA Cup Final was contested by Newcastle United and Blackpool at Wembley on 28 April 1951. Newcastle won 2–0, with both goals scored by Jackie Milburn.
</item 42>

<item 43>
FC Barcelona
In the 2005–06 season, Barcelona repeated their league and Supercup successes. The pinnacle of the league season arrived at the Santiago Bernabéu Stadium in a
3–0 win over Real Madrid. It was Frank Rijkaard's second victory at the Bernabéu, making him the first Barcelona manager to win there twice. Ronaldinho's
performance was so impressive that after his second goal, which was Barcelona's third, some Real Madrid fans gave him a standing ovation. In the Champions
League, Barcelona beat the English club Arsenal in the final. Trailing 1–0 to a 10-man Arsenal and with less than 15 minutes remaining, they came back to win
2–1, with substitute Henrik Larsson, in his final appearance for the club, setting up goals for Samuel Eto'o and fellow substitute Juliano Belletti, for the
club's first European Cup victory in 14 years.
</item 43>

<item 44>
Second City derby
815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final
27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
</item 44>

<item 45>
Cricket World Cup
Sri Lanka as a co-host of the 1996 Cricket World Cup was the first host to win the tournament though the final was held in Pakistan. India won in 2011 as host
and was the first team to win in a final played in their own country. Australia repeated the feat in 2015. England is the only other host to have made the
final, in 1979. Other countries which have achieved or equalled their best World Cup results while co-hosting the tournament are New Zealand as finalists in
2015; Zimbabwe who reached the Super Six in 2003; and Kenya as semi-finalists in 2003. In 1987, co-hosts India and Pakistan both reached the semi-finals, but
were eliminated by Australia and England respectively. Australia in 1992, England in 1999, South Africa in 2003, and Bangladesh in 2011 have been the host teams
that were eliminated in the first round.
</item 45>

<item 46>
A.C. Milan
1968 -- 69, 1988 -- 89, 1989 -- 90, 1993 -- 94, 2002 -- 03, 2006 -- 07 UEFA Cup Winners' Cup 1967 -- 68, 1972 -- 73 UEFA Super Cup 5 1989, 1990, 1994, 2003,
2007 Worldwide Intercontinental Cup 1969, 1989, 1990 FIFA Club World Cup 2007
</item 46>

<item 47>
History of Indian football
Football was introduced to India by British soldiers in the mid-nineteenth century. It spread because of the efforts of Nagendra Prasad Sarbadhikari. In 1888
the Durand Cup was founded by then India's Foreign Secretary, Mortimer Durand at Simla, India. The Durand Cup is the third oldest football competition behind
the FA Cup and the Scottish Cup. It was initiated, as a recreation for British troops stationed in India. Royal Scots Fusiliers won the first edition of the cup
by beating Highland Light Infantry 2 -- 1 in the Final. In 1893 the IFA Shield was founded as the fourth oldest trophy in the world. Calcutta, then capital of
British India, soon became the hub of Indian football. Sarada FC was the oldest Indian football club.
</item 47>

<item 48>
Nottingham Forest F.C.
Forest were founder members of the Football Alliance in 1889 before joining the Football League in 1892. They have since mostly competed in the top two League
tiers except five seasons in the third tier. Forest won the FA Cup in 1898 and 1959. Their most successful period was in the management reign of Brian Clough
and Peter Taylor between 1976 and 1982. With Forest they won the 1977 -- 78 Football League title followed by the 1979 and 1980 European Cups. They also won two
Football League Cups at Forest together. After Taylor left Clough won two more League Cups and two Full Members Cups.
</item 48>

<item 49>
1894–95 FA Cup
The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered
despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash
from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened
a silversmith's business after his retirement from the game.
</item 49>

<item 50>
East Germany–West Germany football rivalry
On national team level West Germany played its first post-war international on 22 November 1950 against Switzerland in Stuttgart, while East Germany played
their first game against Poland on 21 September 1952 in Warsaw and its 293rd and last on 12 September 1990 against Belgium in Brussels. The two sides met just
once on senior national team level, on 22 June 1974, in a group game of the 1974 FIFA World Cup, held in West Germany. The game in Hamburg, in front of 62,000,
was won 1 -- 0 by the guest team courtesy to a goal by Jürgen Sparwasser. East Germany finished the tournament in sixth place while West Germany won the FIFA
World Cup. For the East it was the only participation while the West won the 1954 and 1990 editions as well. The two countries never met again at this level
despite West Germany frequently requesting a rematch but the East declining, despite strong interest from East German players, coaches and fans.
</item 50>

<item 51>
History of Arsenal F.C. (1966–present)
The 2016 / 17 season was one of Arsenal's most testing for competitions in Europe, having taken a race with Liverpool and Manchester City to the final day of
the season. Despite winning 3 - 1 against Everton, results elsewhere meant they only finished fifth, missing out on a Champions League spot for the first time
in two decades. However Arsenal won the FA Cup Final 2 - 1 against Chelsea. This was their third win in four seasons and made them the most successful club in
the history of the competition.
</item 51>

<item 52>
Krystian Pearce
Pearce began his football career with Birmingham City, but never played for their first team. He spent time on loan at Notts County, with whom he made his debut
in the English Football League, Port Vale, Scunthorpe United and Peterborough United before leaving Birmingham permanently for Huddersfield Town in 2010. He
returned to Notts County later that year, and had a spell on loan at Barnet in 2012 before signing for Torquay United in 2013. He spent two seasons with
Torquay, moving on to Mansfield Town in 2015.
</item 52>

<item 53>
Southern Football League
For the 1979–80 season, thirteen Premier Division clubs joined the newly formed Alliance Premier League. The Premier Division and Division One were subsequently
merged, and two regional divisions formed.
</item 53>

<item 54>
FA Cup
ITV lost the rights to the FA Cup beginning with the 2014 -- 15 FA Cup, terrestrial rights will return to BBC Sport, with the final being shown on BBC One while
BT Sport hold the pay TV rights. Under this deal, the BBC will show around the same number of games as ITV and still having the first pick for each round.
</item 54>

<item 55>
Palau Tiger Team
Palau Tiger Team was a Palauan association football club which competed in the Palau Soccer League, the top level league in Palau, in 2006-07, when they
finished fourth losing 2-4 to Mount Everest Nepal in the third place play-off. Due to fragmentary records, it is not known how many other seasons they competed.
</item 55>

<item 56>
Stan Fairbairn
Stan Fairbairn (14 July 1886 – 26 February 1943) was an Australian rules footballer who played with Melbourne in the Victorian Football League (VFL).
</item 56>

<item 57>
El Clásico
The rivalry reflected in El Clásico matches comes about as Real Madrid and Barcelona are the most successful football clubs in Spain. As seen below, Barcelona
leads Real Madrid 94 -- 91 in terms of official overall trophies. While the Inter-Cities Fairs Cup is recognised as the predecessor to the UEFA Cup, it was not
organised by UEFA. Consequently, UEFA does not consider clubs' records in the Fairs Cup to be part of their European record. However, FIFA does view the
competition as a major honour.
</item 57>

<item 58>
Women's bowls in Australia
The first women's bowls match played in Australia took place in Stawell, Victoria in October 1881. The first women's only bowls club was not created for another
seventeen years, when the Rainsford Bowls Club was created on 16 December 1898 at the home of J. Rainsford Needham, who lived in Glenferrie, Victoria. The first
women's bowls association was created in September 1907. The association was called the Victorian Ladies' Bowling Association, and was created by six Melbourne,
Victoria based clubs. It was the first women's bowling association created the world.
</item 58>

<item 59>
2014 Thai League Cup
The Thai League Cup is a knock-out football tournament played in Thai sport. Some games are played as a single match, others are played as two-legged contests.
The 2014 Thai League Cup kicked off on 1 February 2014 with the Bangkok & field regional qualifiers. The Thai League Cup has been readmitted back into Thai
football after a 10-year absence. The Thai League Cup is sponsored by Toyota thus naming it Toyota League Cup. The prize money for this prestigious award is
said to be around 5 million baht and the runners-up will be netting 1 million baht.
</item 59>

<item 60>
2012 NCAA Division I Men's Basketball Tournament
Kentucky defeated Kansas 67 - 59 to win their first national championship since Tubby Smith led the team there in 1998. This was Calipari's first national
championship in four trips to the Final Four, having previously gone there with Kentucky in 2011, Memphis in 2008 and Massachusetts in 1996.
</item 60>

<item 61>
Llanberis F.C.
Llanberis F.C. () are a Welsh football club currently playing in the Welsh Alliance League Division 1. Their ground is located in the centre of the village.
Their nickname is Y Darans.
</item 61>

<item 62>
Liverpool F.C.
Liverpool Football Club is a professional football club in Liverpool, England, that competes in the Premier League, the top tier of English football. The club
has won 5 European Cups, more than any other English club, 3 UEFA Cups, 3 UEFA Super Cups, 18 League titles, 7 FA Cups, 8 League Cups, and 15 FA Community
Shields.
</item 62>

<item 63>
2017 UEFA Super Cup
2017 UEFA Super Cup Match logo Real Madrid Manchester United Date 8 August 2017 (2017 - 08 - 08) Venue Philip II Arena, Skopje Man of the Match Isco (Real
Madrid) Referee Gianluca Rocchi (Italy) Attendance 30,421 Weather Partly cloudy 32 ° C (90 ° F) 48% humidity ← 2016 2018 →
</item 63>

<item 64>
Newcastle United F.C.
The club has been a member of the Premier League for all but three years of the competition's history, spending 85 seasons in the top tier as of May 2016, and
has never dropped below English football's second tier since joining the Football League in 1893. They have won four League Championship titles, six FA Cups and
a Charity Shield, as well as the 1969 Inter-Cities Fairs Cup and the 2006 UEFA Intertoto Cup. Newcastle United has the ninth highest total of trophies won by an
English club. The club's most successful period was between 1904 and 1910, when they won an FA Cup and three of their First Division titles. The club were
highly successful in the Premier League in the 1990s and early 2000s without winning any trophies, but have been mostly struggling since the 2006 -- 07 season,
and were relegated in 2009 and 2016. They returned to the Premiership for the 2017 -- 18 season after winning the Championship title the preceding year.
</item 64>

<item 65>
World Snooker Championship
The World Snooker Championship is the leading snooker tournament both in terms of prestige and prize money. The first championship was held in 1927 and was won
by Joe Davis. Davis won the first 15 championships before retiring from the event, undefeated, after his 1946 success. In the 1950s snooker went into a period
of decline and the championship was not held after 1952, although an unofficial championship was held until 1957. In 1964 the championship was revived on a
challenge basis and in 1969 the championship became a knock - out event again. Since 1977 it has been played at the Crucible Theatre in Sheffield, England. The
tournament is currently played over 17 days and ends on the first Monday in May. In the modern era (since 1969), the best record is that of Stephen Hendry, who
won the title seven times. Steve Davis and Ray Reardon both won six times while Ronnie O'Sullivan has won five titles. The current champion is Mark Selby, who
has won the tournament three times.
</item 65>

<item 66>
List of Juventus F.C. records and statistics
Italy's most successful club of the 20th century and the most successful club in the history of Italian football, Juventus have won the Italian League
Championship, the country's premier football club competition and organised by Lega Nazionale Professionisti Serie A (LNPA), a record 34 times and have the
record of consecutive triumphs in that tournament (seven, between 2011 -- 12 and 2017 -- 18). They have also won the Coppa Italia, the country's primary cup
competition, a record 13 times, becoming the first team to retain the trophy successfully with their triumph in the 1959 -- 60 season, and the first to win it
in three consecutive seasons from the 2014 -- 15 season to the 2016 -- 17 season, and went on to win it a fourth consecutive time in 2017 -- 18. In addition,
the club holds the joint record with Milan for Supercoppa Italiana wins with seven, the most recent coming in 2015.
</item 66>

<item 67>
FA Cup
The FA Cup winners qualify for the following season's UEFA Europa League (formerly named the UEFA Cup; until 1998 they entered the Cup Winners' Cup instead).
This European place applies even if the team is relegated or is not in the English top flight. In the past, if the FA Cup winning team also qualified for the
following season's Champions League or Europa League through their league position, then the losing FA Cup finalist was given the Europa League place instead.
FA Cup winners enter the Europa League at the group stage. Losing finalists, if they entered the Europa League, began earlier, at the play-off or third
qualifying round stage. From the 2015–16 UEFA Europa League season, however, UEFA will not allow the runners-up to qualify for the Europa League through the
competition.
</item 67>

<item 68>
List of winless seasons
A winless season is a regular season in which a sports team fails to win any of their games. The antithesis of a perfect season, this ignominy has been suffered
twelve times in professional American football, six times in arena football, three times in professional Canadian football, once each in American professional
lacrosse and box lacrosse, more than twenty - five times in major Australian football leagues, thirteen times in top - level rugby league, at least twice in top
- level rugby union, and twice in English county cricket.
</item 68>

<item 69>
Newcastle United F.C.
The club found it difficult to adjust to the Second Division and were nearly further relegated in the 1937 -- 38 season, when they were spared on goal averages.
However, when World War II broke in 1939, Newcastle had a chance to regroup, and in the War period, they brought in Jackie Milburn, Tommy Walker and Bobby
Cowell. They were finally promoted back to the First Division at the end of the 1947 -- 48 season. During the 1950s, Newcastle won the FA Cup trophy on three
occasions within a five - year period, beating Blackpool in 1951, Arsenal in 1952, and Manchester City in 1955. However, after this last FA Cup victory the club
fell back into decline and were relegated to the Second Division once again at the end of the 1960 -- 61 season under the management of Charlie Mitten. Mitten
left after one season in the Second Division and was replaced by former player Joe Harvey. Newcastle returned to the First Division at the end of the 1964 -- 65
season after winning the Second Division title.
</item 69>

<item 70>
New England Patriots
The Patriots have appeared in the Super Bowl nine times in franchise history, the most of any team, seven of them since the arrival of head coach Bill Belichick
and quarterback Tom Brady in 2000. The Patriots have since become one of the most successful teams in NFL history, winning 14 AFC East titles in 16 seasons
since 2001, without a losing season in that period. The franchise has since set numerous notable records, including most wins in a ten - year period (126, in
2003 -- 2012), an undefeated 16 - game regular season in 2007, the longest winning streak consisting of regular season and playoff games in NFL history (a 21 -
game streak from October 2003 to October 2004), and the most consecutive division titles won by a team in NFL history (won eight straight division titles from
2009 to 2016). The team owns the record for most Super Bowls reached (seven) and won (five) by a head coach -- quarterback tandem. The Patriots are tied with
the 49ers and Cowboys for the second most Super Bowl wins with five. The Steelers are in front with six.
</item 70>

<item 71>
1959 FA Cup Final
1959 FA Cup Final Event 1958 -- 59 FA Cup Nottingham Forest Luton Town Date 2 May 1959 Venue Wembley Stadium, London Referee Jack Clough (Bolton) Attendance
100,000 ← 1958 1960 →
</item 71>

<item 72>
1931 FA Cup Final
The 1931 FA Cup Final was a football match between West Bromwich Albion and Birmingham, played on 25 April 1931 at the original Wembley Stadium in London. The
showpiece event was the final match of the 1930–31 staging of English football's primary cup competition, the Football Association Challenge Cup (better known
as the FA Cup). The match was the 56th FA Cup Final, the ninth to be played at Wembley.
</item 72>

<item 73>
Greece
The Greek national football team, ranking 12th in the world in 2014 (and having reached a high of 8th in the world in 2008 and 2011), were crowned European
Champions in Euro 2004 in one of the biggest upsets in the history of the sport and became one of the most successful national teams in European football, being
one of only nine national teams to have won the UEFA European Championship. The Greek Super League is the highest professional football league in the country
comprising eighteen teams. The most successful are Olympiacos, Panathinaikos, AEK Athens and PAOK.
</item 73>

<item 74>
BBC Sports Personality of the Year Award
The BBC Sports Personality of the Year Award is the main award of the BBC Sports Personality of the Year ceremony, which takes place each December. The winner
is the sportsperson, judged by a public vote, to have achieved the most that year. The recipient must either be British or reside and play a significant amount
of their sport in the United Kingdom. The winner is selected by a public - vote from a pre-determined shortlist. The most recent award winner is athlete Sir Mo
Farah, who won in 2017.
</item 74>

<item 75>
East Germany–West Germany football rivalry
With the German reunification a special game between the two former countries was planned for 21 November 1990 in Leipzig but was cancelled after a fatal
shooting of a supporter at a game between FC Sachsen Leipzig and FC Berlin by the police on 3 November. West and East Germany had been drawn against each other
for the qualifying of the 1992 UEFA European Football Championship but the latter was withdrawn because of the German reunification.
</item 75>

<item 76>
Second City derby
Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small
Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League
Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League
Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup
1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,
</item 76>

<item 77>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 77>

<item 78>
History of Chelsea F.C.
The 1963 -- 72 seasons saw Chelsea regularly challenge for honours for the first time, although they often narrowly missed out. The League Cup was won in 1965,
the FA Cup in 1970 and the UEFA Cup Winners' Cup in 1971; they were also FA Cup runners - up in 1967 and League Cup runners - up in 1972. Several problems over
the next decade, principally the debt burden caused by an ambitious attempt to redevelop Stamford Bridge, brought the club to the brink of extinction, before a
revival under John Neal in the mid-1980s saw the club win the Second Division title and ultimately re-establish itself in the top flight.
</item 78>

<item 79>
Liverpool F.C.–Manchester United F.C. rivalry
Competition Manchester United wins Draws Liverpool wins League 67 46 55 FA Cup 9 League Cup 0 Europa League 0 Other Total 79 54 65
</item 79>

<item 80>
Manchester City F.C.
The club's most successful period was in the late 1960s and early 1970s, when they won the League Championship, FA Cup, League Cup and European Cup Winners' Cup
under the management team of Joe Mercer and Malcolm Allison. After losing the 1981 FA Cup Final, the club went through a period of decline, culminating in
relegation to the third tier of English football for the only time in their history in 1998. Having regained their Premier League status in the early 2000s, the
club was purchased in 2008 by Abu Dhabi United Group and has since become one of the wealthiest in the world. Since 2011, the club have won five major honours,
including the Premier League in 2012 and 2014.
</item 80>

<item 81>
Paul Rowe (Canadian football)
Born in Victoria, British Columbia, he played for the Calgary Bronks (1938 to 1940) and Calgary Stampeders (1945 to 1950). He was captain of the team when
Calgary won the Grey Cup in 1948 and played in the finals in 1949. In 1948, he was awarded the Dave Dryburgh Memorial Trophy.
</item 81>

<item 82>
Everton F.C.
Formed in 1878, Everton were founding members of The Football League in 1888 and won their first league championship two seasons later. Following four league
titles and two FA Cup wins, Everton experienced a lull in the immediate post World War Two period until a revival in the 1960s which saw the club win two league
championships and an FA Cup. The mid-1980s represented their most recent period of sustained success, with two League Championship successes, an FA Cup, and the
1985 European Cup Winners' Cup. The club's most recent major trophy was the 1995 FA Cup. The club's supporters are known as Evertonians.
</item 82>

<item 83>
1872 FA Cup Final
The 1872 FA Cup Final was a football match between Wanderers and Royal Engineers on 16 March 1872 at Kennington Oval in London. It was the final of the first
staging of the Football Association Challenge Cup (known in the modern era as the FA Cup), which became the primary cup competition in English football and the
oldest football competition in the world. Fifteen teams entered the competition in its first season and, due to the rules in place at the time, Wanderers
reached the final having won only one match in the four preceding rounds. In the semi-finals, they drew with the Scottish club Queen's Park, but reached the
final when the Scots withdrew from the competition as they could not afford to return to London for a replay.
</item 83>

<item 84>
List of Premier League players
The first player to reach the milestone was midfielder Gary Speed, in representation of Leeds United, Everton, Newcastle United and Bolton Wanderers; his 500th
match was Bolton's 4 -- 0 win over West Ham United on 9 December 2006. Speed held the record for most appearances until 14 February 2009, when goalkeeper David
James played his 536th match, for Portsmouth against his former team Manchester City. James ended with 572 appearances, a record which was broken by Ryan Giggs
on 14 May 2011, having played all of his matches for Manchester United. On 25 September 2017, Gareth Barry broke Giggs' record by playing his 633rd match, West
Bromwich Albion's 2 -- 0 loss at Arsenal.
</item 84>

<item 85>
England national football team
The motif of the England national football team has three lions passant guardant, the emblem of King Richard I, who reigned from 1189 to 1199. The lions, often
blue, have had minor changes to colour and appearance. Initially topped by a crown, this was removed in 1949 when the FA was given an official coat of arms by
the College of Arms; this introduced ten Tudor roses, one for each of the regional branches of the FA. Since 2003, England top their logo with a star to
recognise their World Cup win in 1966; this was first embroidered onto the left sleeve of the home kit, and a year later was moved to its current position,
first on the away shirt.
</item 85>

<item 86>
Arkansas Razorbacks football
The Arkansas Razorbacks football program represents the University of Arkansas, located in Fayetteville, Arkansas, in the sport of American football. The
Razorbacks compete in the Football Bowl Subdivision (FBS) of the National Collegiate Athletic Association (NCAA) and the Western Division of the Southeastern
Conference (SEC). The program has 1 claimed national championship awarded by the Football Writers Association of America (FWAA) and Helms Athletic Foundation
(HAF) in 1964, 1 unclaimed national championship awarded by the Foundation for the Analysis of Competitions and Tournaments (FACT) in 1977, 13 conference
championships, 45 All - Americans, and an all - time record of 701 -- 475 -- 40. The Razorbacks are the 23rd - ranked team in college football history by total
number of wins. Home games are played at locations on or near the two largest campuses of the University of Arkansas System: Donald W. Reynolds Razorback
Stadium in Fayetteville, and War Memorial Stadium in Little Rock.
</item 86>

<item 87>
Currie Cup
The Currie Cup is one of the oldest rugby competitions, with the first games played in 1889 but it was only in 1892 that it became officially known as the
Currie Cup. The competition had its humble beginnings as an inter-province competition in 1884, but when the South African Rugby Board was founded in 1889 it
decided to organize a national competition that would involve representative teams from all the major unions. The original participating unions were Western
Province, Griqualand West, Transvaal and Eastern Province. The first tournament was held in Kimberley and was won by Western Province. For a prize they received
a silver cup donated by the South African Rugby Board, now displayed at the SA Rugby Museum in Cape Town. The story of how the Currie Cup came to be comes from
the first overseas rugby team to tour South Africa in 1891, The British Isles, who carried with them a particularly precious bit of cargo. Among the bags, boots
and balls was a golden cup given to them by Sir Donald Currie, owner of Union - Castle Lines, the shipping company that transported them to the southern tip of
Africa.
</item 87>

<item 88>
West Ham United F.C.
Premier League: Home: 6 -- 0 v Barnsley 10 January 1998 Away: 5 -- 0 v Derby County 10 November 2007
</item 88>

<item 89>
A.C. Milan
A.C. Milan honours Type Competition Titles Seasons / Years Domestic Serie A 18 1901, 1906, 1907, 1950 -- 51, 1954 -- 55, 1956 -- 57, 1958 -- 59, 1961 -- 62,
1967 -- 68, 1978 -- 79, 1987 -- 88, 1991 -- 92, 1992 -- 93, 1993 -- 94, 1995 -- 96, 1998 -- 99, 2003 -- 04, 2010 -- 11 Serie B 1980 -- 81, 1982 -- 83 Coppa
Italia 5 1966 -- 67, 1971 -- 72, 1972 -- 73, 1976 -- 77, 2002 -- 03 Supercoppa Italiana 7 1988, 1992, 1993, 1994, 2004, 2011, 2016 Continent European Cup / UEFA
Champions League 7 1962 -- 63, 1968 -- 69,
</item 89>

<item 90>
Premier League
Premier League Founded 20 February 1992 Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number of teams 20 Level on pyramid
Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA Champions League UEFA Europa League
Current champions Chelsea (5th title) (2016 -- 17) Most championships Manchester United (13 titles) TV partners Sky Sports and BT Sport (live matches) Sky
Sports and BBC (highlights) Website premierleague.com 2017 -- 18 Premier League
</item 90>

<item 91>
1976 FA Cup Final
United had finished third in the First Division that season, and were strong favourites, while unfancied Southampton had finished sixth in the Second Division.
In one of the biggest shocks in the history of the final, Southampton won 1 -- 0 through an 83rd - minute goal from Bobby Stokes. It was the first time
Southampton won a major trophy.
</item 91>

<item 92>
Manchester United F.C.
Following an eighth-place finish in the 1969–70 season and a poor start to the 1970–71 season, Busby was persuaded to temporarily resume managerial duties, and
McGuinness returned to his position as reserve team coach. In June 1971, Frank O'Farrell was appointed as manager, but lasted less than 18 months before being
replaced by Tommy Docherty in December 1972. Docherty saved Manchester United from relegation that season, only to see them relegated in 1974; by that time the
trio of Best, Law, and Charlton had left the club. The team won promotion at the first attempt and reached the FA Cup final in 1976, but were beaten by
Southampton. They reached the final again in 1977, beating Liverpool 2–1. Docherty was dismissed shortly afterwards, following the revelation of his affair with
the club physiotherapist's wife.Dave Sexton replaced Docherty as manager in the summer of 1977.
</item 92>

<item 93>
Tony Peña
410 Teams As player Pittsburgh Pirates (1980 -- 1986) St. Louis Cardinals (1987 -- 1989) Boston Red Sox (1990 -- 1993) Cleveland Indians (1994 -- 1996) Chicago
White Sox (1997) Houston Astros (1997) As manager Kansas City Royals (2002 -- 2005) As coach New York Yankees (2006 -- 2017) Career highlights and awards 5 ×
All - Star (1982, 1984 -- 1986, 1989) World Series champion (2009) 4 × Gold Glove Award (1983 -- 1985, 1991) AL Manager of the Year (2003) Member of the
Caribbean Baseball Hall of Fame Induction 2016
</item 93>

<item 94>
Liverpool F.C.
Liverpool's first trophy was the Lancashire League, which it won in the club's first season. In 1901, the club won its first League title, while its first
success in the FA Cup was in 1965. In terms of the number of trophies won, Liverpool's most successful decade was the 1980s, when the club won six League
titles, two FA Cups, four League Cups, five Charity Shields (one shared) and two European Cups.
</item 94>

<item 95>
Newcastle United F.C.
Under Harvey, the club qualified for European competition for the first time after a good run in the 1967 -- 68 season and the following year won the 1969
Inter-Cities Fairs Cup Final, triumphing 6 -- 2 over two legs against Hungary's Újpest in the final.
</item 95>

<item 96>
UConn Huskies women's basketball
UConn owns the two longest winning streaks, any gender, in college basketball history. The longest streak, 111 straight wins, started with a win against
Creighton on November 23, 2014, and ended on March 31, 2017 when a buzzer - beater at the end of the overtime caused a loss in the 2017 NCAA Final Four by
Mississippi State. The second streak counts 90 consecutive wins, including two undefeated seasons (2008 -- 09 and 2009 -- 10), and was delimited by two losses
against Stanford, the first on April 6, 2008 in the National Semifinals of the NCAA Tournament, and the second -- three seasons later -- on December 19, 2010.
</item 96>

<item 97>
1923 FA Cup Final
The 1923 FA Cup Final was an association football match between Bolton Wanderers and West Ham United on 28 April 1923 at the original Wembley Stadium in London.
The showpiece match of English football's primary cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the first
football match to be played at Wembley Stadium. King George V was in attendance to present the trophy to the winning team.
</item 97>

<item 98>
98th Grey Cup
The 98th Grey Cup was a Canadian football game played between the Eastern Division champion Montreal Alouettes and Western Division champion Saskatchewan
Roughriders to decide the champion of the Canadian Football League (CFL) for the 2010 season. In a rematch of the 97th Grey Cup, the Alouettes defeated the
Roughriders for the second year in a row, 21–18, becoming the first team in 13 years to win back-to-back Grey Cups.
</item 98>

<item 99>
Currie Cup
Sir Donald was clear with his instructions -- hand this trophy over to the team in South Africa that gives you the best game; and after a spirited display where
the unbeaten British Lions narrowly won 3 - 0, Griqualand West became the first ever holders of the Currie Cup. They then handed the trophy over to the South
African rugby board and it became the floating trophy for the Currie Cup competition. The inaugural Currie Cup tournament was thus held in 1892 with Western
Province earning the honour of holding it aloft as the first official winners.
</item 99>

<item 100>
Arthur James (footballer)
Arthur James (January 1855 – June 1911) was an English footballer who played as an outside right for Small Heath Alliance, later to become Birmingham City, from
the foundation of the club in 1875 until his career was ended by injury in 1887.
</item 100>
=== END ITEM id=af80fd4478c0f100 ===
