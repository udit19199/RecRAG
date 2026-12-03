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

=== ITEM id=5f53754647c10483 ===
Gold sentences and facts:
Sentence 0: Between the 1992–93 season and the 2012–13 season, Premier League clubs had won the UEFA Champions League four times (as well as supplying five of the runners-up), behind Spain's La Liga with six wins, and Italy's Serie A with five wins, and ahead of, among others, Germany's Bundesliga with three wins (see table here). The FIFA Club World Cup (or the FIFA Club World Championship, as it was originally called) has been won by Premier league clubs once (Manchester United in 2008), and they have also been runners-up twice, behind Brazil's Brasileirão with four wins, and Spain's La Liga and Italy's Serie A with two wins each (see table here).
  Fact 0.0: Between the 1992–93 season and the 2012–13 season, Premier League clubs won the UEFA Champions League four times.
  Fact 0.1: Between the 1992–93 season and the 2012–13 season, Premier League clubs supplied five UEFA Champions League runners-up.
  Fact 0.2: Between the 1992–93 season and the 2012–13 season, Spain's La Liga won the UEFA Champions League six times, more than Premier League clubs.
  Fact 0.3: Between the 1992–93 season and the 2012–13 season, Italy's Serie A won the UEFA Champions League five times.
  Fact 0.4: Between the 1992–93 season and the 2012–13 season, Germany's Bundesliga won the UEFA Champions League three times.
  Fact 0.5: Between the 1992–93 season and the 2012–13 season, Premier League clubs had more UEFA Champions League wins than Germany's Bundesliga.
Sentence 1: The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
  Fact 1.0: The FIFA Club World Cup, also called the FIFA Club World Championship as it was originally called, has been won by Premier League clubs once.
  Fact 1.1: The only FIFA Club World Cup won by Premier League clubs was won by Manchester United in 2008.
  Fact 1.2: Premier League clubs have been runners-up in the FIFA Club World Cup twice.
  Fact 1.3: Brazil's Brasileirão has four FIFA Club World Cup wins, more than the Premier League clubs' two runners-up finishes.
  Fact 1.4: Spain's La Liga has two FIFA Club World Cup wins.
  Fact 1.5: Italy's Serie A has two FIFA Club World Cup wins.

Retrieved items:
<item 1>
El Clásico
El Clásico Team kits -- Real Madrid in white, Barcelona in blue and red Locale Spain Teams Barcelona Real Madrid Latest meeting Barcelona 5 -- 1 Real Madrid La
Liga (28 October 2018) Next meeting Real Madrid v. Barcelona La Liga (3 March 2019) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics
Meetings total Competitive matches: 238 Exhibition matches: 34 Total matches: 272 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona
(20) Total matches: Barcelona (113) Most player appearances Manolo Sanchís (43) Top scorer Lionel Messi (26) Largest victory Real Madrid 11 -- 1 Barcelona Copa
del Rey (19 June 1943)
</item 1>

<item 2>
2014 Thai League Cup
The Thai League Cup is a knock-out football tournament played in Thai sport. Some games are played as a single match, others are played as two-legged contests.
The 2014 Thai League Cup kicked off on 1 February 2014 with the Bangkok & field regional qualifiers. The Thai League Cup has been readmitted back into Thai
football after a 10-year absence. The Thai League Cup is sponsored by Toyota thus naming it Toyota League Cup. The prize money for this prestigious award is
said to be around 5 million baht and the runners-up will be netting 1 million baht.
</item 2>

<item 3>
History of Arsenal F.C. (1966–present)
The 2016 / 17 season was one of Arsenal's most testing for competitions in Europe, having taken a race with Liverpool and Manchester City to the final day of
the season. Despite winning 3 - 1 against Everton, results elsewhere meant they only finished fifth, missing out on a Champions League spot for the first time
in two decades. However Arsenal won the FA Cup Final 2 - 1 against Chelsea. This was their third win in four seasons and made them the most successful club in
the history of the competition.
</item 3>

<item 4>
FIFA World Cup
The current format of the competition involves a qualification phase, which currently takes place over the preceding three years, to determine which teams
qualify for the tournament phase, which is often called the World Cup Finals. After this, 32 teams, including the automatically qualifying host nation (s),
compete in the tournament phase for the title at venues within the host nation (s) over a period of about a month.
</item 4>

<item 5>
FIFA World Cup
FIFA World Cup Founded 1930; 88 years ago (1930) Region International (FIFA) Number of teams 32 (finals) 211 (eligible to enter qualification) Related
competitions FIFA Confederations Cup Current champions France (2nd title) Most successful team (s) Brazil (5 titles) Television broadcasters List of
broadcasters Website fifa.com/worldcup/
</item 5>

<item 6>
Manchester United F.C.
The club holds the record for most top - division titles (20) -- including a record 13 Premier League titles -- and FA Community Shields (21). It was also the
first English club to win the European Cup in 1968, and, as of 2017, is the only British club to have won the Club World Cup, in 2008. United also became the
sole British club to win the Intercontinental Cup, in 1999. The club's most recent trophy came in May 2017, with the 2016 -- 17 UEFA Europa League.
</item 6>

<item 7>
East Germany–West Germany football rivalry
With the German reunification a special game between the two former countries was planned for 21 November 1990 in Leipzig but was cancelled after a fatal
shooting of a supporter at a game between FC Sachsen Leipzig and FC Berlin by the police on 3 November. West and East Germany had been drawn against each other
for the qualifying of the 1992 UEFA European Football Championship but the latter was withdrawn because of the German reunification.
</item 7>

<item 8>
Premier League records and statistics
Most points in a season: 95, Chelsea (2004 -- 05) Fewest points in a season: 11, Derby County (2007 -- 08) Most points in a season without winning the league:
89, Manchester United (2011 -- 12) Fewest points in a season while winning the league: 75, Manchester United (1996 -- 97) Most points in a season while being
relegated: 42 games: 49, Crystal Palace (1992 -- 93) 38 games: 42, West Ham United (2002 -- 03) Fewest points in a season while surviving relegation: 34, West
Bromwich Albion (2004 -- 05)
</item 8>

<item 9>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 9>

<item 10>
Premier League
Between the 1992–93 season and the 2012–13 season, Premier League clubs had won the UEFA Champions League four times (as well as supplying five of the
runners-up), behind Spain's La Liga with six wins, and Italy's Serie A with five wins, and ahead of, among others, Germany's Bundesliga with three wins (see
table here). The FIFA Club World Cup (or the FIFA Club World Championship, as it was originally called) has been won by Premier league clubs once (Manchester
United in 2008), and they have also been runners-up twice, behind Brazil's Brasileirão with four wins, and Spain's La Liga and Italy's Serie A with two wins
each (see table here).
</item 10>

<item 11>
El Clásico
El Clásico Team kits Locale Spain Teams Barcelona Real Madrid Latest meeting Real Madrid 2 -- 0 Barcelona Supercopa de España (16 August 2017) Next meeting Real
Madrid v Barcelona La Liga (23 December 2017) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics Meetings total Competitive matches: 235
Exhibition matches: 34 Total matches: 269 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona (20) Total matches: Barcelona (111) Most
player appearances Manolo Sanchís (43) Top scorer Lionel Messi (25) Largest victory Real Madrid 11 -- 1 Barcelona Copa del Rey (19 June 1943)
</item 11>

<item 12>
FC Barcelona
On 4 January 2016, Barcelona's transfer ban ended. The same day, they registered 77 players across all categories and ages, and both last summer signings Arda
Turan and Aleix Vidal became eligible to play with the first team. On 10 February, qualifying for the sixth Copa del Rey final in the last eight seasons, Luis
Enrique’s Barcelona broke the club's record of 28 consecutive games unbeaten in all competitions set by Guardiola’s team in the 2010–11 season, with a 1–1 draw
with Valencia in the second leg of the 2015–16 Copa del Rey.
</item 12>

<item 13>
Liverpool F.C.
Liverpool Football Club is a professional football club in Liverpool, England, that competes in the Premier League, the top tier of English football. The club
has won 5 European Cups, more than any other English club, 3 UEFA Cups, 3 UEFA Super Cups, 18 League titles, 7 FA Cups, 8 League Cups, and 15 FA Community
Shields.
</item 13>

<item 14>
List of Chelsea F.C. managers
Name Nat Tenure Honours Ted Drake England 1952 -- 1961 1955 First Division 1955 FA Charity Shield Tommy Docherty Scotland 1961 -- 1967 1965 Football League Cup
Dave Sexton England 1967 -- 1974 1970 FA Cup 1971 European Cup Winners' Cup John Neal England 1981 -- 1985 1984 Second Division John Hollins England 1985 --
1988 1986 Full Members Cup Bobby Campbell England 1988 -- 1991 1989 Second Division 1990 Full Members Cup Ruud Gullit Netherlands 1996 -- 1998 1997 FA Cup
Gianluca Vialli Italy 1998 -- 2000 1998 Football League Cup 1998 UEFA Cup Winners' Cup 1998 UEFA Super Cup 2000 FA Cup 2000 FA Charity Shield José Mourinho
Portugal 2004 -- 2007 2013 -- 2015 2005 Football League Cup 2005 Premier League 2005 FA Community Shield 2006 Premier League 2007 Football League Cup 2007 FA
Cup 2015 Football League Cup 2015 Premier League Guus
</item 14>

<item 15>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 15>

<item 16>
List of Premier League managers
Sam Allardyce has managed the most teams in the Premier League, having taken charge of seven different clubs: Bolton Wanderers, Newcastle United, Blackburn
Rovers, West Ham United, Sunderland, Crystal Palace and Everton.
</item 16>

<item 17>
List of National Basketball Association longest winning streaks
This is a list of the longest winning streaks in National Basketball Association (NBA) history. The list includes streaks that started at the end of one season
and carried over into the following season. There are two lists, streaks that consist entirely of regular - season games and streaks made up of playoff games
only. The Los Angeles Lakers hold the record for the longest winning streak in NBA history. They won 33 straight games in the 1971 -- 72 season, compiling a
season - best 69 -- 13 record and went on to win the NBA Finals. In the 2016 -- 17 season, the Golden State Warriors posted a season - best 67 -- 15 regular -
season record and began the 2017 playoffs with a 15 game win - streak, the most consecutive wins in NBA playoff history. They went on to win the NBA
Championship with a 16 -- 1 (. 941 winning percentage) record, the best playoff record in NBA history.
</item 17>

<item 18>
FC Barcelona
Barcelona is one of three founding members of the Primera División that have never been relegated from the top division, along with Athletic Bilbao and Real
Madrid. In 2009, Barcelona became the first Spanish club to win the continental treble consisting of La Liga, Copa del Rey, and the UEFA Champions League, and
also became the first football club to win six out of six competitions in a single year, completing the sextuple in also winning the Spanish Super Cup, UEFA
Super Cup and FIFA Club World Cup. In 2011, the club became European champions again and won five trophies. This Barcelona team, which reached a record six
consecutive Champions League semi-finals and won 14 trophies in just four years under Pep Guardiola, is considered by some in the sport to be the greatest team
of all time. In June 2015, Barcelona became the first European club in history to achieve the continental treble twice.
</item 18>

<item 19>
2012–13 Premier League
The 2012–13 Premier League (known as the Barclays Premier League for sponsorship reasons) was the 21st season of the Premier League, the English professional
league for association football clubs, since its establishment in 1992. The fixture schedule was released on 18 June 2012. The season began on 18 August 2012
and ended on 19 May 2013.
</item 19>

<item 20>
Challenge Cup
Challenge Cup Current season or competition:: 2017 Challenge Cup Sport Rugby league Instituted 1896 Inaugural season 1896 -- 97 Number of teams 100 + Countries
England Wales Scotland France Canada Winners Hull (5th title) (2017) Most titles Wigan (19 titles) Website challenge cup Broadcast partner Sky Sports BBC
Related competition Super League Championship League 1 National Conference League
</item 20>

<item 21>
Southern Football League
For the 1979–80 season, thirteen Premier Division clubs joined the newly formed Alliance Premier League. The Premier Division and Division One were subsequently
merged, and two regional divisions formed.
</item 21>

<item 22>
Atlanta Braves
From 1991 to 2005, the Braves were one of the most successful teams in baseball, winning division titles an unprecedented 14 consecutive times (omitting the
strike - shortened 1994 season in which there were no official division champions), and producing the greatest pitching rotation in the history of baseball. The
Braves won the NL West 1991 -- 93 and the NL East 1995 -- 2005, and they returned to the playoffs as the National League Wild Card in 2010. The Braves advanced
to the World Series five times in the 1990s, winning the title in 1995. Since their debut in the National League in 1876, the franchise has won 17 divisional
titles, 17 National League pennants, and three World Series championships -- in 1914 as the Boston Braves, in 1957 as the Milwaukee Braves, and in 1995 in
Atlanta. The Braves are the only Major League Baseball franchise to have won the World Series in three different home cities.
</item 22>

<item 23>
Premier League
Premier League Founded 20 February 1992; 26 years ago (1992 - 02 - 20) Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number
of teams 20 Level on pyramid Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA
Champions League UEFA Europa League Current champions Manchester City (3rd title) (2017 -- 18) Most championships Manchester United (13 titles) Most appearances
Gareth Barry (653) Top goalscorer Alan Shearer (260 goals) TV partners Sky Sports and BT Sport (live matches) Sky Sports and BBC (highlights) Website
premierleague.com 2018 -- 19 Premier League
</item 23>

<item 24>
Forbes' list of the most valuable sports teams
The world's most valuable sports teams, as ranked annually by the American magazine Forbes, include teams from association football, American football,
baseball, and basketball. National Football League franchise Dallas Cowboys, valued at $4.2 billion, was named the world's most valuable sports team of 2017,
becoming the first non-association football team to top Forbes' ranking since its inception in 2010. English club Manchester United (2010 -- 12) and Spanish
club Real Madrid (2013 -- 15) have previously each been named the most valuable team three times.
</item 24>

<item 25>
A.C. Milan
1968 -- 69, 1988 -- 89, 1989 -- 90, 1993 -- 94, 2002 -- 03, 2006 -- 07 UEFA Cup Winners' Cup 1967 -- 68, 1972 -- 73 UEFA Super Cup 5 1989, 1990, 1994, 2003,
2007 Worldwide Intercontinental Cup 1969, 1989, 1990 FIFA Club World Cup 2007
</item 25>

<item 26>
FC Barcelona
Barcelona won the treble in the 2014–2015 season, winning La Liga, Copa del Rey and UEFA Champions League titles, and became the first European team to have won
the treble twice. On 17 May, the club clinched their 23rd La Liga title after defeating Atlético Madrid. This was Barcelona's seventh La Liga title in the last
ten years. On 30 May, the club defeated Athletic Bilbao in the Copa del Rey final at Camp Nou. On 6 June, Barcelona won the UEFA Champions League final with a
3–1 win against Juventus, which completed the treble, the club's second in 6 years. Barcelona's attacking trio of Messi, Suárez and Neymar, dubbed MSN, scored
122 goals in all competitions, the most in a season for an attacking trio in Spanish football history.
</item 26>

<item 27>
List of FIFA World Cup records and statistics
1930: Argentina, 18 goals 1934: Italy, 12 goals 1938: Hungary, 15 goals 1950: Brazil, 22 goals 1954: Hungary, 27 goals 1958: France, 23 goals 1962: Brazil, 14
goals 1966: Portugal, 17 goals 1970: Brazil, 19 goals 1974: Poland, 16 goals 1978: Argentina & Netherlands, 15 goals each 1982: France, 16 goals 1986:
Argentina, 14 goals 1990: West Germany, 15 goals 1994: Sweden, 15 goals 1998: France, 15 goals 2002: Brazil, 18 goals 2006: Germany, 14 goals 2010: Germany, 16
goals 2014: Germany, 18 goals 2018: Belgium, 16 goals
</item 27>

<item 28>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 28>

<item 29>
2016 UEFA Champions League Final
The 2016 UEFA Champions League Final was the final match of the 2015 -- 16 UEFA Champions League, the 61st season of Europe's premier club football tournament
organised by UEFA, and the 24th season since it was renamed from the European Champion Clubs' Cup to the UEFA Champions League. It was played at the San Siro
stadium in Milan, Italy, on 28 May 2016, between Spanish teams Real Madrid and Atlético Madrid, in a repeat of the 2014 final. It was the second time in the
tournament's history that both finalists were from the same city. Real Madrid won 5 -- 3 on a penalty shoot - out after a 1 -- 1 draw at the end of extra time,
securing a record - extending 11th title in the competition.
</item 29>

<item 30>
2017–18 NBA season
The 2017 -- 18 NBA season will be the 72nd season of the National Basketball Association (NBA). The regular season will begin on October 17, 2017, earlier than
previous seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosting a game
against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played
on February 18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14,
2018.
</item 30>

<item 31>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 31>

<item 32>
Premier League
Stadium attendances are a significant source of regular income for Premier League clubs. For the 2009–10 season, average attendances across the league clubs
were 34,215 for Premier League matches with a total aggregate attendance figure of 13,001,616. This represents an increase of 13,089 from the average attendance
of 21,126 recorded in the league's first season (1992–93). However, during the 1992–93 season the capacities of most stadiums were reduced as clubs replaced
terraces with seats in order to meet the Taylor Report's 1994–95 deadline for all-seater stadiums. The Premier League's record average attendance of 36,144 was
set during the 2007–08 season. This record was then beaten in the 2013–14 season recording an average attendance of 36,695 with a total attendance of just under
14 million, the highest average in England's top flight since 1950.
</item 32>

<item 33>
List of WWE Champions
The championship is generally contested in professional wrestling matches, in which participants execute scripted finishes rather than contend in direct
competition. Some reigns were held by champions using a ring name, while others use their real name. The first champion was Buddy Rogers, who won the
championship in 1963. The champion with the single longest reign is Bruno Sammartino with a reign of 2,803 days, while the record for longest combined reign is
also held by Sammartino at 4,040. The current champion is AJ Styles, who is in his second reign. He won the championship by defeating Jinder Mahal on SmackDown
in Manchester, England on November 7, 2017.
</item 33>

<item 34>
FC Barcelona
In the 2005–06 season, Barcelona repeated their league and Supercup successes. The pinnacle of the league season arrived at the Santiago Bernabéu Stadium in a
3–0 win over Real Madrid. It was Frank Rijkaard's second victory at the Bernabéu, making him the first Barcelona manager to win there twice. Ronaldinho's
performance was so impressive that after his second goal, which was Barcelona's third, some Real Madrid fans gave him a standing ovation. In the Champions
League, Barcelona beat the English club Arsenal in the final. Trailing 1–0 to a 10-man Arsenal and with less than 15 minutes remaining, they came back to win
2–1, with substitute Henrik Larsson, in his final appearance for the club, setting up goals for Samuel Eto'o and fellow substitute Juliano Belletti, for the
club's first European Cup victory in 14 years.
</item 34>

<item 35>
Manchester City F.C.
The club's most successful period was in the late 1960s and early 1970s, when they won the League Championship, FA Cup, League Cup and European Cup Winners' Cup
under the management team of Joe Mercer and Malcolm Allison. After losing the 1981 FA Cup Final, the club went through a period of decline, culminating in
relegation to the third tier of English football for the only time in their history in 1998. Having regained their Premier League status in the early 2000s, the
club was purchased in 2008 by Abu Dhabi United Group and has since become one of the wealthiest in the world. Since 2011, the club have won five major honours,
including the Premier League in 2012 and 2014.
</item 35>

<item 36>
Nottingham Forest F.C.
Forest were founder members of the Football Alliance in 1889 before joining the Football League in 1892. They have since mostly competed in the top two League
tiers except five seasons in the third tier. Forest won the FA Cup in 1898 and 1959. Their most successful period was in the management reign of Brian Clough
and Peter Taylor between 1976 and 1982. With Forest they won the 1977 -- 78 Football League title followed by the 1979 and 1980 European Cups. They also won two
Football League Cups at Forest together. After Taylor left Clough won two more League Cups and two Full Members Cups.
</item 36>

<item 37>
New England Patriots
The Patriots have appeared in the Super Bowl nine times in franchise history, the most of any team, seven of them since the arrival of head coach Bill Belichick
and quarterback Tom Brady in 2000. The Patriots have since become one of the most successful teams in NFL history, winning 14 AFC East titles in 16 seasons
since 2001, without a losing season in that period. The franchise has since set numerous notable records, including most wins in a ten - year period (126, in
2003 -- 2012), an undefeated 16 - game regular season in 2007, the longest winning streak consisting of regular season and playoff games in NFL history (a 21 -
game streak from October 2003 to October 2004), and the most consecutive division titles won by a team in NFL history (won eight straight division titles from
2009 to 2016). The team owns the record for most Super Bowls reached (seven) and won (five) by a head coach -- quarterback tandem. The Patriots are tied with
the 49ers and Cowboys for the second most Super Bowl wins with five. The Steelers are in front with six.
</item 37>

<item 38>
UEFA Champions League
First qualifying round: €220,000 Second qualifying round: €320,000 Losers third qualifying round: €420,000 Losers play - off round: €3,000,000 Winners play -
off round: €2,000,000 Base fee for group stage: €12,700,000 Group match victory: €1,500,000 Group match draw: €500,000 Round of 16: €6,000,000 Quarter - finals:
€6,500,000 Semi-finals: €7,500,000 Losing finalist: €11,000,000 Winning the Final: €15,500,000
</item 38>

<item 39>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Top seed Houston Rockets Top scorer James Harden (Houston) Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 39>

<item 40>
UEFA Euro 2012 Final
The UEFA Euro 2012 Final was a football match that took place on 1 July 2012 at the Olympic Stadium in Kiev, Ukraine, to determine the winner of UEFA Euro 2012.
Spain, who had won Euro 2008, successfully defended their title with a 4–0 win over Italy, becoming the first team to win two consecutive European
Championships, and the first team to win three consecutive major tournaments – Euro 2008, the 2010 World Cup and Euro 2012. It was the greatest margin of
victory in the history of the European Championship finals, and the fourth time that teams who played each other in the group stage played each other again in
the final (1988, 1996 and 2004).
</item 40>

<item 41>
List of Juventus F.C. records and statistics
Italy's most successful club of the 20th century and the most successful club in the history of Italian football, Juventus have won the Italian League
Championship, the country's premier football club competition and organised by Lega Nazionale Professionisti Serie A (LNPA), a record 34 times and have the
record of consecutive triumphs in that tournament (seven, between 2011 -- 12 and 2017 -- 18). They have also won the Coppa Italia, the country's primary cup
competition, a record 13 times, becoming the first team to retain the trophy successfully with their triumph in the 1959 -- 60 season, and the first to win it
in three consecutive seasons from the 2014 -- 15 season to the 2016 -- 17 season, and went on to win it a fourth consecutive time in 2017 -- 18. In addition,
the club holds the joint record with Milan for Supercoppa Italiana wins with seven, the most recent coming in 2015.
</item 41>

<item 42>
FA Cup
The FA Cup winners qualify for the following season's UEFA Europa League (formerly named the UEFA Cup; until 1998 they entered the Cup Winners' Cup instead).
This European place applies even if the team is relegated or is not in the English top flight. In the past, if the FA Cup winning team also qualified for the
following season's Champions League or Europa League through their league position, then the losing FA Cup finalist was given the Europa League place instead.
FA Cup winners enter the Europa League at the group stage. Losing finalists, if they entered the Europa League, began earlier, at the play-off or third
qualifying round stage. From the 2015–16 UEFA Europa League season, however, UEFA will not allow the runners-up to qualify for the Europa League through the
competition.
</item 42>

<item 43>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 43>

<item 44>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosted a game against the
Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played on February
18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14, 2018.
</item 44>

<item 45>
List of Premier League players
The first player to reach the milestone was midfielder Gary Speed, in representation of Leeds United, Everton, Newcastle United and Bolton Wanderers; his 500th
match was Bolton's 4 -- 0 win over West Ham United on 9 December 2006. Speed held the record for most appearances until 14 February 2009, when goalkeeper David
James played his 536th match, for Portsmouth against his former team Manchester City. James ended with 572 appearances, a record which was broken by Ryan Giggs
on 14 May 2011, having played all of his matches for Manchester United. On 25 September 2017, Gareth Barry broke Giggs' record by playing his 633rd match, West
Bromwich Albion's 2 -- 0 loss at Arsenal.
</item 45>

<item 46>
1932 Albanian First Division
The 1932 Albanian First Division is the second season of the second tier of football in Albania. The league was played between April and May 1932 and it was
divided into 3 groups, Group A being an exhibition tournament and the winners of Group B and C played each other in the final. The final was played between SK
Kavajë and SK Vlorë, which was won by SK Kavajë 3-1 to be crowned champions.
</item 46>

<item 47>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 47>

<item 48>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 48>

<item 49>
Manchester United F.C. in European football
After their Champions League wins in 1999 and 2008, Manchester United also competed as UEFA's representatives at the 2000 FIFA Club World Championship and the
2008 FIFA Club World Cup. They were knocked out of the 2000 tournament at the group stage, but went on to win the 2008 competition, becoming the first English
side to do so.
</item 49>

<item 50>
History of Chelsea F.C.
The 1963 -- 72 seasons saw Chelsea regularly challenge for honours for the first time, although they often narrowly missed out. The League Cup was won in 1965,
the FA Cup in 1970 and the UEFA Cup Winners' Cup in 1971; they were also FA Cup runners - up in 1967 and League Cup runners - up in 1972. Several problems over
the next decade, principally the debt burden caused by an ambitious attempt to redevelop Stamford Bridge, brought the club to the brink of extinction, before a
revival under John Neal in the mid-1980s saw the club win the Second Division title and ultimately re-establish itself in the top flight.
</item 50>

<item 51>
Premier League
The Football Association Premier League Ltd (FAPL) is operated as a corporation and is owned by the 20 member clubs. Each club is a shareholder, with one vote
each on issues such as rule changes and contracts. The clubs elect a chairman, chief executive, and board of directors to oversee the daily operations of the
league. The Football Association is not directly involved in the day - to - day operations of the Premier League, but has veto power as a special shareholder
during the election of the chairman and chief executive and when new rules are adopted by the league.
</item 51>

<item 52>
El Clásico
Real Madrid leads the head to head results in competitive matches with 95 wins to Barcelona's 91, while Barcelona leads in total matches with 111 wins to Real
Madrid's 99. Along with Athletic Bilbao, they are the only clubs in La Liga to have never been relegated.
</item 52>

<item 53>
David Beckham
By Christmas 2004, with the team sitting in second position in the league, García Remón was dismissed, and Vanderlei Luxemburgo became the new head coach.
However, the well-travelled Brazilian failed to inspire the team to the title as Real again finished the season in second position. On 3 December 2005, Beckham
was sent off for the third time that season in a league match against Getafe CF. A day later Luxemburgo was sacked and was replaced by Juan Ramón López Caro. By
the end of that season, Beckham led La Liga in number of assists.
</item 53>

<item 54>
2018 FIFA World Cup
2018 FIFA World Cup Чемпионат мира по футболу FIFA 2018 Chempionat mira po futbolu FIFA 2018 2018 FIFA World Cup official logo Tournament details Host country
Russia Dates 14 June -- 15 July Teams 32 (from 5 confederations) Venue (s) 12 (in 11 host cities) Final positions Champions France (2nd title) Runners - up
Croatia Third place Belgium Fourth place England Tournament statistics Matches played 64 Goals scored 169 (2.64 per match) Attendance 3,031,768 (47,371 per
match) Top scorer (s) Harry Kane (6 goals) Best player (s) Luka Modrić Best young player Kylian Mbappé Best goalkeeper Thibaut Courtois Fair play award Spain ←
2014 2022 →
</item 54>

<item 55>
UEFA Men's Player of the Year Award
Year Player Club UEFA Best Player in Europe Award 2010 -- 11 Lionel Messi Barcelona 2011 -- 12 Andrés Iniesta Barcelona 2012 -- 13 Franck Ribéry Bayern Munich
2013 -- 14 Cristiano Ronaldo Real Madrid 2014 -- 15 Lionel Messi Barcelona 2015 -- 16 Cristiano Ronaldo Real Madrid UEFA Men's Player of the Year Award 2016 --
17 Cristiano Ronaldo Real Madrid
</item 55>

<item 56>
Newcastle United F.C.
Under Harvey, the club qualified for European competition for the first time after a good run in the 1967 -- 68 season and the following year won the 1969
Inter-Cities Fairs Cup Final, triumphing 6 -- 2 over two legs against Hungary's Újpest in the final.
</item 56>

<item 57>
London
London's most popular sport is football and it has fourteen League football clubs, including five in the Premier League: Arsenal, Chelsea, Crystal Palace,
Tottenham Hotspur, and West Ham United. Among other professional teams based in London include Fulham, Queens Park Rangers, Millwall and Charlton Athletic. In
May 2012, Chelsea became the first London club to win the UEFA Champions League. Aside from Arsenal, Chelsea and Tottenham, none of the other London clubs have
ever won the national league title.
</item 57>

<item 58>
Cleveland Browns
Since resuming operations in 1999, the Browns have struggled to find success. They have had only two winning seasons (in 2002 and 2007), one playoff appearance
(2002), and no playoff wins. The franchise has also been noted for a lack of stability with quarterbacks, having started 28 players in the position since 1999.
Through the end of the 2017 season, the Browns' win -- loss record since returning to the NFL in 1999 is 88 -- 216. In 2017, the Browns became only the second
team in league history to finish a season with an 0 -- 16 record, joining the 2008 Detroit Lions, and after the Buffalo Bills broke their 17 - year playoff
drought in 2017, the Browns now also hold the longest active playoff drought in the NFL, at 15 seasons.
</item 58>

<item 59>
A.C. Milan
A.C. Milan honours Type Competition Titles Seasons / Years Domestic Serie A 18 1901, 1906, 1907, 1950 -- 51, 1954 -- 55, 1956 -- 57, 1958 -- 59, 1961 -- 62,
1967 -- 68, 1978 -- 79, 1987 -- 88, 1991 -- 92, 1992 -- 93, 1993 -- 94, 1995 -- 96, 1998 -- 99, 2003 -- 04, 2010 -- 11 Serie B 1980 -- 81, 1982 -- 83 Coppa
Italia 5 1966 -- 67, 1971 -- 72, 1972 -- 73, 1976 -- 77, 2002 -- 03 Supercoppa Italiana 7 1988, 1992, 1993, 1994, 2004, 2011, 2016 Continent European Cup / UEFA
Champions League 7 1962 -- 63, 1968 -- 69,
</item 59>

<item 60>
Season structure of the NHL
The season structure of the National Hockey League (NHL) is divided into the regular season and the Stanley Cup playoffs. In the regular season, which generally
runs from early October through early April, teams play 82 games which determine their standings. The three highest - placed teams in each division and two wild
card teams per conference enter the playoff elimination tournament to determine the Stanley Cup champion.
</item 60>

<item 61>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 61>

<item 62>
2013–14 Algerian Ligue Professionnelle 1
The 2013–14 Algerian Ligue Professionnelle 1 will be the 50th season of the Algerian Ligue Professionnelle 1 since its establishment in 1962. A total of 16
teams will contest the league, with ES Sétif as the defending champions for the second time consecutively. The league is scheduled to begin on August 24, 2013.
</item 62>

<item 63>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 25 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (15 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 63>

<item 64>
2016 FIFA Club World Cup
The 2016 FIFA Club World Cup (officially known as the FIFA Club World Cup Japan 2016 presented by Alibaba YunOS Auto for sponsorship reasons) was the 13th
edition of the FIFA Club World Cup, a FIFA - organised international club football tournament between the champion clubs from each of the six continental
confederations, as well as the national league champion from the host country. The tournament was hosted by Japan. Real Madrid won their second Club World Cup,
defeating hosts Kashima Antlers in the final.
</item 64>

<item 65>
2001–02 WCHL season
The 2001-02 West Coast Hockey League season was the seventh season of the West Coast Hockey League, a North American minor professional league. Eight teams
participated in the regular season, and the Fresno Falcons were the league champions.
</item 65>

<item 66>
List of Indian Premier League seasons and results
Indian Premier League (IPL) Countries India Administrator IPL Governing Council, BCCI Format Twenty20 First tournament 2008 Last tournament 2017 Next tournament
2018 Tournament format Double round - robin league and Playoffs Number of teams 8 Current champion Mumbai Indians (3rd title) Most successful Mumbai Indians
(2013, 2015, 2017) Most runs Suresh Raina (4540) Most wickets Lasith Malinga (154) TV List of broadcasters Website iplt20.com 2017 IPL season
</item 66>

<item 67>
Premier League
Premier League Founded 20 February 1992 Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number of teams 20 Level on pyramid
Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA Champions League UEFA Europa League
Current champions Chelsea (5th title) (2016 -- 17) Most championships Manchester United (13 titles) TV partners Sky Sports and BT Sport (live matches) Sky
Sports and BBC (highlights) Website premierleague.com 2017 -- 18 Premier League
</item 67>

<item 68>
Kobe Bryant
5 × NBA champion (2000 -- 2002, 2009, 2010) 2 × NBA Finals MVP (2009, 2010) NBA Most Valuable Player (2008) 18 × NBA All - Star (1998, 2000 -- 2016) 4 × NBA All
- Star Game MVP (2002, 2007, 2009, 2011) 11 × All - NBA First Team (2002 -- 2004, 2006 -- 2013) 2 × All - NBA Second Team (2000, 2001) 2 × All - NBA Third Team
(1999, 2005) 9 × NBA All - Defensive First Team (2000, 2003, 2004, 2006 -- 2011) 3 × NBA All - Defensive Second Team (2001, 2002, 2012) 2 × NBA scoring champion
(2006, 2007) NBA Slam Dunk Contest champion (1997) NBA All - Rookie Second Team (1997) Naismith Prep Player of the Year (1996)
</item 68>

<item 69>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 69>

<item 70>
2018–19 NHL season
The 2018 -- 19 NHL season will be the 102nd season of operation (101st season of play) of the National Hockey League. 31 teams will be competing in an 82 - game
regular season. The regular season is scheduled to begin on October 3, 2018, and will end on April 6, 2019. The 2019 Stanley Cup playoffs will then begin a few
days afterwards, with the Stanley Cup Finals held in early June.
</item 70>

<item 71>
Winning streak
The longest winning streak in Major League Baseball that does not include a tie is 22 games, achieved by the Cleveland Indians in 2017, which is also the
longest winning streak in the American League. The National League record for consecutive wins without a tie is 21 games, by the 1935 Chicago Cubs.
</item 71>

<item 72>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 72>

<item 73>
FC Barcelona
In 2010, Forbes evaluated Barcelona's worth to be around €752 million (USD $1 billion), ranking them fourth after Manchester United, Real Madrid, and Arsenal,
based on figures from the 2008–09 season. According to Deloitte, Barcelona had a recorded revenue of €366 million in the same period, ranking second to Real
Madrid, who generated €401 million in revenue. In 2013, Forbes magazine ranked Barcelona the third most valuable sports team in the world, behind Real Madrid
and Manchester United, with a value of $2.6 billion. In 2014, Forbes ranked them the second most valuable sports team in the world, worth $3.2 billion, and
Deloitte ranked them the world's fourth richest football club in terms of revenue, with an annual turnover of €484.6 million.
</item 73>

<item 74>
1979–80 Coupe de France
The 1979–80 Coupe de France was the 63rd Coupe de France, France's annual national football cup competition. It was won by AS Monaco, who defeated US Orléans in
the final.
</item 74>

<item 75>
Newcastle United F.C.
The club has been a member of the Premier League for all but three years of the competition's history, spending 85 seasons in the top tier as of May 2016, and
has never dropped below English football's second tier since joining the Football League in 1893. They have won four League Championship titles, six FA Cups and
a Charity Shield, as well as the 1969 Inter-Cities Fairs Cup and the 2006 UEFA Intertoto Cup. Newcastle United has the ninth highest total of trophies won by an
English club. The club's most successful period was between 1904 and 1910, when they won an FA Cup and three of their First Division titles. The club were
highly successful in the Premier League in the 1990s and early 2000s without winning any trophies, but have been mostly struggling since the 2006 -- 07 season,
and were relegated in 2009 and 2016. They returned to the Premiership for the 2017 -- 18 season after winning the Championship title the preceding year.
</item 75>

<item 76>
List of winless seasons
A winless season is a regular season in which a sports team fails to win any of their games. The antithesis of a perfect season, this ignominy has been suffered
twelve times in professional American football, six times in arena football, three times in professional Canadian football, once each in American professional
lacrosse and box lacrosse, more than twenty - five times in major Australian football leagues, thirteen times in top - level rugby league, at least twice in top
- level rugby union, and twice in English county cricket.
</item 76>

<item 77>
UEFA Euro 2016 Final
The UEFA Euro 2016 Final was a football match that took place on 10 July 2016 at the Stade de France in Saint - Denis, France, to determine the winners of UEFA
Euro 2016. Portugal defeated the hosts and two - time winners France 1 -- 0 after extra time, with a goal from substitute Eder, to claim its first major
tournament title. In doing so, they became the tenth nation to win the UEFA European Championship, 12 years after losing their first final at home in 2004.
France became the second host team to lose the final, after Portugal in 2004, and suffered their first defeat at a major tournament hosted in the country since
the 1960 European Nations' Cup third - place playoff against Czechoslovakia. This was the fifth European Championship final to end in a draw after 90 minutes of
play, and the second whose winners were decided by extra time, after the inaugural final in 1960.
</item 77>

<item 78>
Everton F.C.
Formed in 1878, Everton were founding members of The Football League in 1888 and won their first league championship two seasons later. Following four league
titles and two FA Cup wins, Everton experienced a lull in the immediate post World War Two period until a revival in the 1960s which saw the club win two league
championships and an FA Cup. The mid-1980s represented their most recent period of sustained success, with two League Championship successes, an FA Cup, and the
1985 European Cup Winners' Cup. The club's most recent major trophy was the 1995 FA Cup. The club's supporters are known as Evertonians.
</item 78>

<item 79>
List of National Basketball Association annual scoring leaders
Wilt Chamberlain holds the all - time records for total points scored (4,029) and points per game (50.4) in a season; both records were achieved in the 1961 --
62 season. He also holds the rookie records for points per game when he averaged 37.6 points in the 1959 -- 60 season. Among active players, Kevin Durant has
the highest point total (2,593) and the highest scoring average (32.0) in a season; both were achieved in the 2013 -- 14 season.
</item 79>

<item 80>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 80>

<item 81>
List of NASCAR Manufacturers' champions
In the 60 seasons the Championship has been awarded, only nine different manufacturers have won it. Chevrolet has been the most successful, with 39 titles. The
second most successful is Ford, with 15 titles.
</item 81>

<item 82>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 82>

<item 83>
2017 NBA Finals
The 2017 NBA Finals was the championship series of the National Basketball Association (NBA)'s 2016 -- 17 season and conclusion of the season's playoffs. The
Western Conference champion Golden State Warriors defeated the defending NBA champion and Eastern Conference champion Cleveland Cavaliers 4 games to 1. This
Finals was the first time in NBA history the same two teams had met for a third consecutive year. The Cavaliers sought to repeat as champions after winning the
championship in 2016, while the Warriors won the first meeting in 2015. Golden State earned home court advantage with a 2016 -- 17 regular season record of 67
-- 15, while Cleveland finished the regular season with a 51 -- 31 record. The Warriors entered the 2017 Finals after becoming the first team in NBA playoff
history to start 12 -- 0, while the Cavaliers entered the 2017 Finals with a 12 -- 1 record during the first three rounds of the postseason. The Warriors' 15 --
0 start in the playoffs is the most consecutive postseason wins in NBA history and their 16 -- 1 record is the best winning percentage (. 941) in NBA Playoff
history.
</item 83>

<item 84>
Liverpool F.C.–Manchester United F.C. rivalry
Competition Manchester United wins Draws Liverpool wins League 67 46 55 FA Cup 9 League Cup 0 Europa League 0 Other Total 79 54 65
</item 84>

<item 85>
Cristiano Ronaldo
A Portuguese international, Ronaldo was named the best Portuguese player of all time by the Portuguese Football Federation in 2015. He made his senior debut for
Portugal in 2003 at age 18, and has since had over 150 caps, including appearing and scoring in eight major tournaments, becoming Portugal's most capped player
and his country's all - time top goalscorer. He scored his first international goal at Euro 2004 and helped Portugal reach the final. He took over full
captaincy in July 2008, leading Portugal to their first - ever triumph in a major tournament by winning Euro 2016, and received the Silver Boot as the second -
highest goalscorer of the tournament, before becoming the highest European international goalscorer of all - time. One of the most marketable athletes in the
world, he was ranked the world's highest - paid athlete by Forbes in 2016 and 2017, as well as the world's most famous athlete by ESPN in 2016, 2017 and 2018.
</item 85>

<item 86>
Liverpool F.C.
Liverpool's first trophy was the Lancashire League, which it won in the club's first season. In 1901, the club won its first League title, while its first
success in the FA Cup was in 1965. In terms of the number of trophies won, Liverpool's most successful decade was the 1980s, when the club won six League
titles, two FA Cups, four League Cups, five Charity Shields (one shared) and two European Cups.
</item 86>

<item 87>
List of UEFA club competition winners
Real Madrid hold the record for the most overall titles, with 22 followed by Milan's 17 titles. Spanish teams hold the record for the most wins in each of the
three main UEFA club competitions: Real Madrid, with thirteen European Cup / UEFA Champions League titles; Sevilla, with five UEFA Cup / UEFA Europa League
titles; and Barcelona, with four Cup Winners' Cup titles. Milan share the most Super Cup wins (five) with Barcelona, and the most Intercontinental Cup wins
(three) with Real Madrid. German clubs Hamburg, Schalke 04 and Stuttgart, and Spanish club Villarreal are the record holders by titles won in the UEFA Intertoto
Cup (twice each).
</item 87>

<item 88>
Cleveland Cavaliers
LeBron James returned to the Cavs in 2014 -- 15 and led the team back to the playoffs for the first time since 2010, where they claimed their second Eastern
Conference championship. The following season, Cleveland again won the Eastern Conference and returned to the NBA Finals, where they won their first NBA
championship and first major sports title in the city since 1964. The 2016 NBA Finals victory over the Golden State Warriors marked the first time in Finals
history a team had come back to win the series after trailing three games to one. Through the 2016 -- 17 season, the Cavs have made 21 playoff appearances, and
won six Central Division titles, four Eastern Conference titles, and one NBA title.
</item 88>

<item 89>
2015–16 Leicester City F.C. season
Games played 43 (38 Premier League) (2 FA Cup) (3 League Cup) Games won 25 (23 Premier League) (0 FA Cup) (2 League Cup) Games drawn 12 (12 Premier League) (1
FA Cup) (1 League Cup) Games lost 4 (3 Premier League) (1 FA Cup) Goals scored 76 (67 Premier League) (2 FA Cup) (7 League Cup) Goals conceded 42 (35 Premier
League) (4 FA Cup) (3 League Cup) Goal difference + 34 (+ 32 Premier League) (- 2 FA Cup) (+ 4 League Cup) Clean sheets 14 (14 Premier League) Most appearances
42 Appearances (Marc Albrighton) Top scorer 24 Goals (Jamie Vardy) Winning Percentage Overall: 21 / 36 (58.33%)
</item 89>

<item 90>
Premier League
The Premier League is particularly popular in Asia, where it is the most widely distributed sports programme. In Australia, Fox Sports broadcasts almost all of
the season's 380 matches live, and Foxtel gives subscribers the option of selecting which Saturday 3pm match to watch. In India, the matches are broadcast live
on STAR Sports. In China, the broadcast rights were awarded to Super Sports in a six-year agreement that began in the 2013–14 season. As of the 2013–14 season,
Canadian broadcast rights to the Premier League are jointly owned by Sportsnet and TSN, with both rival networks holding rights to 190 matches per season.
</item 90>

<item 91>
Real Madrid CF
Real Madrid Club de Fútbol (Spanish pronunciation: [reˈal maˈðɾið ˈkluβ ðe ˈfuðβol] (listen), meaning Royal Madrid Football Club), commonly referred to as Real
Madrid, is a Spanish professional football club based in Madrid.
</item 91>

<item 92>
FC Barcelona
There is often a fierce rivalry between the two strongest teams in a national league, and this is particularly the case in La Liga, where the game between
Barcelona and Real Madrid is known as El Clásico. From the start of national competitions the clubs were seen as representatives of two rival regions in Spain:
Catalonia and Castile, as well as of the two cities. The rivalry reflects what many regard as the political and cultural tensions felt between Catalans and the
Castilians, seen by one author as a re-enactment of the Spanish Civil War.
</item 92>

<item 93>
List of La Liga top scorers
La Liga's all - time top goalscorer is Lionel Messi, who also holds the record for most goals scored in a season with 50 goals in 2011 - 12. Athletic Bilbao's
Telmo Zarra, who was the competition's all - time top scorer until 2014, was top scorer in six seasons between 1945 and 1953. Four other players -- Lionel
Messi, Real Madrid's Alfredo Di Stéfano, Quini of Sporting de Gijón and Barcelona, and Hugo Sánchez of Atlético Madrid and Real Madrid -- each finished as top
scorer in five seasons.
</item 93>

<item 94>
Greece
The Greek national football team, ranking 12th in the world in 2014 (and having reached a high of 8th in the world in 2008 and 2011), were crowned European
Champions in Euro 2004 in one of the biggest upsets in the history of the sport and became one of the most successful national teams in European football, being
one of only nine national teams to have won the UEFA European Championship. The Greek Super League is the highest professional football league in the country
comprising eighteen teams. The most successful are Olympiacos, Panathinaikos, AEK Athens and PAOK.
</item 94>

<item 95>
2017 NFL season
The 2017 regular season's 256 games will be played over a 17 - week schedule which began on September 7. Each of the league's 32 teams plays a 16 - game
schedule, with one bye week for each team. The slate also features games on Monday nights. There are games played on Thursday, including the National Football
League Kickoff game in prime time on September 7 and games on Thanksgiving Day. The regular season will conclude with a full slate of 16 games on Sunday,
December 31, all of which will be intra -- division matchups, as it has been since 2010.
</item 95>

<item 96>
2014–15 Oman Professional League
The 2014-15 Oman Professional League (known as the "Omantel Professional League" for sponsorship reasons) was the 39th edition of the top football league in
Oman. The season began on 11 September 2014, and concluded on 28 May 2015. Al-Nahda Club were the defending champions, having won their third title in the
previous 2013–14 season. On Saturday, 9 May 2015, Al-Oruba SC were crowned the champions of the 2014–15 Oman Professional League with three games to spare after
Sur SC was held to a 2-2 draw by Al-Suwaiq Club at the Al-Seeb Stadium. Al-Oruba who had beaten Sohar SC, 1-0 on Friday took their tally to 48 points from 23
matches, gaining an unassailable lead of eight points ahead of second-placed Sur. Sur, which needed to win on Saturday to keep their title hopes alive, and
settled for one point to take its tally to 40 points, helping the fierce rivals from Sur city to win their 4th domestic title.
</item 96>

<item 97>
El Clásico
The rivalry reflected in El Clásico matches comes about as Real Madrid and Barcelona are the most successful football clubs in Spain. As seen below, Barcelona
leads Real Madrid 94 -- 91 in terms of official overall trophies. While the Inter-Cities Fairs Cup is recognised as the predecessor to the UEFA Cup, it was not
organised by UEFA. Consequently, UEFA does not consider clubs' records in the Fairs Cup to be part of their European record. However, FIFA does view the
competition as a major honour.
</item 97>

<item 98>
FC Barcelona
Barcelona Full name Futbol Club Barcelona Nickname (s) Barça or Blaugrana (team) Culés or Barcelonistas (supporters) Blaugranes or Azulgranas (supporters) Short
name FCB Founded 29 November 1899; 117 years ago (1899 - 11 - 29) as Foot - Ball Club Barcelona Ground Camp Nou Ground Capacity 99,354 President Josep Maria
Bartomeu Coach Ernesto Valverde League La Liga 2016 -- 17 La Liga, 2nd Website Club website Home colours Away colours Third colours Current season
</item 98>

<item 99>
List of Chelsea F.C. managers
League Cup 2007 FA Cup 2015 Football League Cup 2015 Premier League Guus Hiddink Netherlands 2009 2015 -- 2016 2009 FA Cup Carlo Ancelotti Italy 2009 -- 2011
2009 FA Community Shield 2010 Premier League 2010 FA Cup Roberto Di Matteo Italy 2012 2012 FA Cup 2012 UEFA Champions League Rafael Benítez Spain 2012 -- 2013
2013 UEFA Europa League Antonio Conte Italy 2016 -- 2018 2017 Premier League 2018 FA Cup
</item 99>

<item 100>
Gareth Southgate
He won the League Cup with both Aston Villa and Middlesbrough (in 1995 -- 96 and 2003 -- 04 respectively), and captained Crystal Palace to win the First
Division championship in 1993 -- 94. He also played in the 2000 FA Cup Final for Villa and the 2006 UEFA Cup Final for Middlesbrough. Internationally, Southgate
made 57 appearances for the England national team between 1995 and 2004, featuring in the 1998 FIFA World Cup and both the 1996 and 2000 European Championships.
His playing career ended in May 2006 at the age of 35, and after more than 500 league appearances.
</item 100>
=== END ITEM id=5f53754647c10483 ===
