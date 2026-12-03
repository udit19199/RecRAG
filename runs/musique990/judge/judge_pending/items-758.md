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

This file has 2 items.

=== ITEM id=4a31903c2e2f5f78 ===
Gold sentences and facts:
Sentence 0: After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft, but dealt to the Colorado Rapids in April of the following year in exchange for a Youth International slot to be held by Toronto until 2009. He was waived by the Rapids before the 2008 season.
  Fact 0.0: After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft.
  Fact 0.1: Toronto FC dealt Cancela to the Colorado Rapids in April of the following year in exchange for a Youth International slot.
  Fact 0.2: The Youth International slot was to be held by Toronto until 2009.
  Fact 0.3: The Colorado Rapids waived Cancela before the 2008 season.
Sentence 1: The Colorado Rapids are an American professional soccer club based in the Denver suburb of Commerce City, Colorado. The Rapids compete in Major League Soccer (MLS) as a member of the Western Conference. The franchise began play in 1996 as one of the charter clubs in MLS.
  Fact 1.0: The Colorado Rapids are an American professional soccer club.
  Fact 1.1: The Colorado Rapids are based in the Denver suburb of Commerce City, Colorado.
  Fact 1.2: The Colorado Rapids compete in Major League Soccer (MLS).
  Fact 1.3: The Colorado Rapids compete as a member of the Western Conference.
  Fact 1.4: The Colorado Rapids franchise began play in 1996.
  Fact 1.5: The Colorado Rapids were one of the charter clubs in MLS.

Retrieved items:
<item 1>
Premier League
Between the 1992–93 season and the 2012–13 season, Premier League clubs had won the UEFA Champions League four times (as well as supplying five of the
runners-up), behind Spain's La Liga with six wins, and Italy's Serie A with five wins, and ahead of, among others, Germany's Bundesliga with three wins (see
table here). The FIFA Club World Cup (or the FIFA Club World Championship, as it was originally called) has been won by Premier league clubs once (Manchester
United in 2008), and they have also been runners-up twice, behind Brazil's Brasileirão with four wins, and Spain's La Liga and Italy's Serie A with two wins
each (see table here).
</item 1>

<item 2>
Manny Machado
Manuel Arturo Machado (Spanish: (maˈtʃaðo); born July 6, 1992) is a Dominican - American professional baseball third baseman and shortstop for the Baltimore
Orioles of Major League Baseball (MLB). He was very highly recruited from an early age and attended Brito High School in Miami and was drafted by the Orioles
with the third overall pick in the 2010 Major League Baseball draft. He bats and throws right - handed. He was raised in Miami, Florida.
</item 2>

<item 3>
California Golden Seals
The California Golden Seals were a team in the National Hockey League (NHL) from 1967 to 1976. Initially named California Seals, the team was renamed Oakland
Seals partway through the 1967 -- 68 season (on December 8, 1967), and then to California Golden Seals in 1970. The Seals were one of six teams added to the
league as part of the 1967 NHL expansion. Based in Oakland, California, they played their home games at the Oakland -- Alameda County Coliseum Arena. However,
the Seals were never successful at the gate, and eventually moved to Cleveland to become the Cleveland Barons in 1976.
</item 3>

<item 4>
UEFA Champions League
First qualifying round: €220,000 Second qualifying round: €320,000 Losers third qualifying round: €420,000 Losers play - off round: €3,000,000 Winners play -
off round: €2,000,000 Base fee for group stage: €12,700,000 Group match victory: €1,500,000 Group match draw: €500,000 Round of 16: €6,000,000 Quarter - finals:
€6,500,000 Semi-finals: €7,500,000 Losing finalist: €11,000,000 Winning the Final: €15,500,000
</item 4>

<item 5>
Christian Sánchez (Mexican footballer)
Christian Emmanuel Sánchez Narváez (born April 4, 1989 in Guadalajara, Jalisco) is a Mexican football defender who plays for Alebrijes de Oaxaca in Ascenso MX.
Sánchez was a member of the 2005 FIFA U-17 World Championship squad that won the championship. Sánchez was transferred to Monarcas Morelia on December 14, 2009
but was released after the season.
</item 5>

<item 6>
A.C. Milan
1968 -- 69, 1988 -- 89, 1989 -- 90, 1993 -- 94, 2002 -- 03, 2006 -- 07 UEFA Cup Winners' Cup 1967 -- 68, 1972 -- 73 UEFA Super Cup 5 1989, 1990, 1994, 2003,
2007 Worldwide Intercontinental Cup 1969, 1989, 1990 FIFA Club World Cup 2007
</item 6>

<item 7>
FC Barcelona
In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors. In the following season, under coach Luis, Barcelona won the
Copa del Rey, beating Real Madrid. However, Maradona's time with Barcelona was short-lived and he soon left for Napoli. At the start of the 1984–85 season,
Terry Venables was hired as manager and he won La Liga with noteworthy displays by German midfielder Bernd Schuster. The next season, he took the team to their
second European Cup final, only to lose on penalties to Steaua Bucureşti during a dramatic evening in Seville.
</item 7>

<item 8>
Tom Liner
Tom Liner (born November 27, 1970, in Redwood City, California) is a former U.S. soccer goalkeeper who currently coaches the Foothill College men’s soccer team.
He played two seasons in Major League Soccer with the San Jose Clash as well as in the USISL and lower Austrian divisions.
</item 8>

<item 9>
Nanjing
As a major Chinese city, Nanjing is home to many professional sports teams. Jiangsu Sainty, the football club currently staying in Chinese Super League, is a
long-term tenant of Nanjing Olympic Sports Center. Jiangsu Nangang Basketball Club is a competitive team which has long been one of the major clubs fighting for
the title in China top level league, CBA. Jiangsu Volleyball men and women teams are also traditionally considered as at top level in China volleyball league.
</item 9>

<item 10>
Buffalo Braves
The Buffalo Braves were an American professional basketball franchise based in Buffalo, New York. The Braves competed in the National Basketball Association
(NBA) as a member club of the league's Eastern Conference Atlantic Division from 1970 until 1978. In 1978, Braves owner John Y. Brown Jr. swapped franchises
with then - Boston Celtics owner Irv Levin, who then moved the team to San Diego, where it was renamed the San Diego Clippers. The franchise moved to Los
Angeles in 1984, and is now known as the Los Angeles Clippers.
</item 10>

<item 11>
Naji Shushan
Naji Shushan (; born January 14, 1981 in Tripoli, Libya) is a Libyan football defender currently playing for Alahly. He was a member of the Libya national
football team.
</item 11>

<item 12>
UDRA
UDRA (União Desportiva Rei Amador) is a football club that plays in the São Tomé and Príncipe Championship. The team is based in the southern part of the island
of São Tomé in the city of São João dos Angolares and plays at Campo de Ribeira Peixe nearby. The club is named after Rei Amador, a slave king in Angolares
mythology.
</item 12>

<item 13>
Everton F.C.
The club also owned and operated a professional basketball team, by the name of Everton Tigers, who compete in the elite British Basketball League. The team was
launched in the summer of 2007 as part of the clubs' Community programme, and play their home games at the Greenbank Sports Academy. The team was an amalgam of
the Toxteth Tigers community youth programme which started in 1968. The team quickly became one of the most successful in the league winning the BBL Cup in 2009
and the play-offs in 2010. However Everton withdrew funding before the 2010–11 season and the team was re launched as the Mersey Tigers.
</item 13>

<item 14>
El Clásico
El Clásico Team kits Locale Spain Teams Barcelona Real Madrid Latest meeting Real Madrid 2 -- 0 Barcelona Supercopa de España (16 August 2017) Next meeting Real
Madrid v Barcelona La Liga (23 December 2017) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics Meetings total Competitive matches: 235
Exhibition matches: 34 Total matches: 269 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona (20) Total matches: Barcelona (111) Most
player appearances Manolo Sanchís (43) Top scorer Lionel Messi (25) Largest victory Real Madrid 11 -- 1 Barcelona Copa del Rey (19 June 1943)
</item 14>

<item 15>
FC Barcelona
In the 2005–06 season, Barcelona repeated their league and Supercup successes. The pinnacle of the league season arrived at the Santiago Bernabéu Stadium in a
3–0 win over Real Madrid. It was Frank Rijkaard's second victory at the Bernabéu, making him the first Barcelona manager to win there twice. Ronaldinho's
performance was so impressive that after his second goal, which was Barcelona's third, some Real Madrid fans gave him a standing ovation. In the Champions
League, Barcelona beat the English club Arsenal in the final. Trailing 1–0 to a 10-man Arsenal and with less than 15 minutes remaining, they came back to win
2–1, with substitute Henrik Larsson, in his final appearance for the club, setting up goals for Samuel Eto'o and fellow substitute Juliano Belletti, for the
club's first European Cup victory in 14 years.
</item 15>

<item 16>
Amanda Cinalli
Amanda Cinalli (born May 10, 1986, in Cleveland, Ohio) is an American soccer forward who played for Atlanta Beat of Women's Professional Soccer, Chicago Red
Stars in Women's Premier Soccer League Elite and was a member of the United States U-23 women's national soccer team. She attended Laurel School in Shaker
Heights, Ohio, and Notre Dame University
</item 16>

<item 17>
Polideportivo Huerta del Rey
Polideportivo Huerta del Rey is an arena located in Valladolid, Spain. It is primarily used for team handball and is the home arena of BM Atlético Valladolid
and BM Aula Cultural. From 1976 to 1985 it was the home of CB Valladolid in basketball, before moving to the Pabellón Polideportivo Pisuerga which is used by
the handball team for European matches. The arena holds 3,500 people.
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
Baseball in Japan
The first Japanese professional league was formed in 1936, and by 1950 had grown big enough to divide into two leagues, known as Nippon Professional Baseball
(NPB). (It is called Puro Yakyū (プロ野球), which simply is a translation of professional baseball.) The Central League included the established teams, and the
Pacific League was made up of new teams and players. The Pacific League uses the designated hitter style of play. The pro baseball season is eight months long
with games beginning in April. Teams play 144 games (as compared to the 162 games of the American major league teams), followed by a playoff system, culminating
in a championship held in October, known as the Japan Series.
</item 19>

<item 20>
Mido (footballer)
Mido started his career with Zamalek in Egypt in 1999. He left the club for Gent of Belgium in 2000, where he won the Belgian Ebony Shoe. This led to a move to
Dutch side Ajax in 2001, from where he joined Celta Vigo on loan in 2003. His next destination was Marseille in France and he left them for Italian side Roma in
2004. He joined English side Tottenham Hotspur on an 18 - month loan in 2005 and eventually joined the club permanently in 2006. He left the club in 2007 to
join Middlesbrough, from whom he joined Wigan Athletic, Zamalek, West Ham United and Ajax on loan. In 2011, he rejoined Zamalek, before joining Barnsley in
2012. He also played for Egypt 51 times, scoring 20 goals. Mido retired from football in June 2013.
</item 20>

<item 21>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 21>

<item 22>
A.C. Milan
A.C. Milan honours Type Competition Titles Seasons / Years Domestic Serie A 18 1901, 1906, 1907, 1950 -- 51, 1954 -- 55, 1956 -- 57, 1958 -- 59, 1961 -- 62,
1967 -- 68, 1978 -- 79, 1987 -- 88, 1991 -- 92, 1992 -- 93, 1993 -- 94, 1995 -- 96, 1998 -- 99, 2003 -- 04, 2010 -- 11 Serie B 1980 -- 81, 1982 -- 83 Coppa
Italia 5 1966 -- 67, 1971 -- 72, 1972 -- 73, 1976 -- 77, 2002 -- 03 Supercoppa Italiana 7 1988, 1992, 1993, 1994, 2004, 2011, 2016 Continent European Cup / UEFA
Champions League 7 1962 -- 63, 1968 -- 69,
</item 22>

<item 23>
Gianluca Bollini
Gianluca Bollini is a Sammarinese footballer who plays for Sporting NovaValmarecchia and the San Marino national football team. He was born March 24, 1980.
</item 23>

<item 24>
Arena Football League
Plans for arena football were put on hold in 1982 as the United States Football League was launched. Foster left the NFL to accept a position in the USFL. He
eventually became executive vice-president with the Chicago Blitz, where he returned to his concept of arena football. In 1983, he began organizing the test
game in his spare time from his job with the Blitz. By 1985, the USFL had ceased football operations and he began devoting all his time to arena football, and
on April 27, 1986, his concept was realized when the test game was played.
</item 24>

<item 25>
Cuevas de San Clemente
Cuevas de San Clemente is a municipality located in the province of Burgos, Castile and León, Spain. According to the 2004 census (INE), the municipality has a
population of 59 inhabitants.
</item 25>

<item 26>
2001–02 WCHL season
The 2001-02 West Coast Hockey League season was the seventh season of the West Coast Hockey League, a North American minor professional league. Eight teams
participated in the regular season, and the Fresno Falcons were the league champions.
</item 26>

<item 27>
Major League Baseball
Major League Baseball (MLB) is a professional baseball organization, the oldest of the four major professional sports leagues in the United States and Canada. A
total of 30 teams play in the National League (NL) and American League (AL), with 15 teams in each league. The NL and AL operated as separate legal entities
from 1876 and 1901 respectively. After cooperating but remaining legally separate entities since 1903, the leagues merged into a single organization led by the
Commissioner of Baseball in 2000. The organization also oversees Minor League Baseball, which comprises about 240 teams affiliated with the Major League clubs.
With the World Baseball Softball Confederation, MLB manages the international World Baseball Classic tournament.
</item 27>

<item 28>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 25 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (15 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 28>

<item 29>
Hugo Casillas
Hugo Casillas (born December 8, 1981 in Guadalajara, Jalisco) is a Mexican soccer player who currently plays defense for Anaheim Bolts of the Professional Arena
Soccer League.
</item 29>

<item 30>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 30>

<item 31>
Tony Peña
Tony Peña Peña in 2012 Catcher / Manager Born: (1957 - 06 - 04) June 4, 1957 (age 61) Monte Cristi, Dominican Republic Batted: Right Threw: Right MLB debut
September 1, 1980, for the Pittsburgh Pirates Last MLB appearance September 28, 1997, for the Houston Astros MLB statistics Batting average. 260 Home runs 107
Runs batted in 708 Managerial record 198 -- 285 Winning%. 410 Teams As player Pittsburgh Pirates (1980 -- 1986) St.
</item 31>

<item 32>
El Clásico
The rivalry reflected in El Clásico matches comes about as Real Madrid and Barcelona are the most successful football clubs in Spain. As seen below, Barcelona
leads Real Madrid 94 -- 91 in terms of official overall trophies. While the Inter-Cities Fairs Cup is recognised as the predecessor to the UEFA Cup, it was not
organised by UEFA. Consequently, UEFA does not consider clubs' records in the Fairs Cup to be part of their European record. However, FIFA does view the
competition as a major honour.
</item 32>

<item 33>
Tucson Amigos
The Tucson Amigos were a soccer club based in Tucson, Arizona that competed in the SISL, USISL and United Soccer Leagues. Founder of the Tucson Amigos was
Dennis Archer a local business owner of the Tucson Amigos Indoor Soccer Center.
</item 33>

<item 34>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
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
1932 Albanian First Division
The 1932 Albanian First Division is the second season of the second tier of football in Albania. The league was played between April and May 1932 and it was
divided into 3 groups, Group A being an exhibition tournament and the winners of Group B and C played each other in the final. The final was played between SK
Kavajë and SK Vlorë, which was won by SK Kavajë 3-1 to be crowned champions.
</item 36>

<item 37>
FA Cup
The FA Cup winners qualify for the following season's UEFA Europa League (formerly named the UEFA Cup; until 1998 they entered the Cup Winners' Cup instead).
This European place applies even if the team is relegated or is not in the English top flight. In the past, if the FA Cup winning team also qualified for the
following season's Champions League or Europa League through their league position, then the losing FA Cup finalist was given the Europa League place instead.
FA Cup winners enter the Europa League at the group stage. Losing finalists, if they entered the Europa League, began earlier, at the play-off or third
qualifying round stage. From the 2015–16 UEFA Europa League season, however, UEFA will not allow the runners-up to qualify for the Europa League through the
competition.
</item 37>

<item 38>
FA Cup
Chasetown, whilst playing at Level 8 of English football during the 2007–08 competition, are the lowest-ranked team to play in the Third Round Proper (final 64,
of 731 teams entered that season). Chasetown was then a member of the Southern League Division One Midlands (a lower level within the Southern Football League),
when they lost to Football League Championship (Level 2) team Cardiff City, the eventual FA Cup runners-up that year. Their success earned the lowly
organisation over £60,000 in prize money.
</item 38>

<item 39>
Isotopes Park
Isotopes Park is a minor league baseball stadium located in Albuquerque, New Mexico and is the home field of the Albuquerque Isotopes of the Pacific Coast
League, the Triple-A affiliate of the Colorado Rockies. The facility was also previously used by the baseball program of the University of New Mexico. The
stadium also hosts New Mexico United, an expansion team in the United Soccer League that began play in 2019.
</item 39>

<item 40>
Palau Tiger Team
Palau Tiger Team was a Palauan association football club which competed in the Palau Soccer League, the top level league in Palau, in 2006-07, when they
finished fourth losing 2-4 to Mount Everest Nepal in the third place play-off. Due to fragmentary records, it is not known how many other seasons they competed.
</item 40>

<item 41>
Montreal Impact
The Montreal Impact () is a Canadian professional soccer team based in Montreal, Quebec. The Impact competes as a member of the Eastern Conference in Major
League Soccer (MLS). The team began play in 2012 as an expansion team of the league, being the league's third Canadian club, and replaced the North American
Soccer League team of the same name.
</item 41>

<item 42>
Francisco Bojado
Francisco Bojado (born May 11, 1983 in Guadalajara, Jalisco, Mexico) is a Mexican professional boxer in the Light Welterweight division and represented Mexico
at the 2000 Olympic Games. He's a former IBA Continental, WBC Youth World, and WBC Continental Americas Light Welterweight Champion. Francisco is also the
brother of amateur boxer, Angel Bojado.
</item 42>

<item 43>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 43>

<item 44>
Ulises Solís
José Ulises Solís Perez (born August 28, 1981 in Guadalajara, Jalisco, Mexico) is a Mexican professional boxer and is the current IBF light Flyweight champion.
He recently got into a street fight with light middleweight champ Saul Alvarez and had his jaw broken. He plans on pressing charges against Alvarez. His brother
also is current WBA Super Featherweight Champion Jorge Solís.
</item 44>

<item 45>
Tony Peña
410 Teams As player Pittsburgh Pirates (1980 -- 1986) St. Louis Cardinals (1987 -- 1989) Boston Red Sox (1990 -- 1993) Cleveland Indians (1994 -- 1996) Chicago
White Sox (1997) Houston Astros (1997) As manager Kansas City Royals (2002 -- 2005) As coach New York Yankees (2006 -- 2017) Career highlights and awards 5 ×
All - Star (1982, 1984 -- 1986, 1989) World Series champion (2009) 4 × Gold Glove Award (1983 -- 1985, 1991) AL Manager of the Year (2003) Member of the
Caribbean Baseball Hall of Fame Induction 2016
</item 45>

<item 46>
Unidad Deportiva Acapulco
Unidad Deportiva Acapulco ("English:Acapulco Sports Complex") is a sports complex composed of a 13,000-seat soccer and track and field stadium and a baseball
stadium which can seat thousands. The soccer/track stadium, which originally seated 8,600, is currently home to the Guerreros Acapulco soccer team of the
Mexican Segunda División Profesional, which began play in 2009. The baseball stadium is currently used for amateur and semi-pro baseball, and skateboarding.
</item 46>

<item 47>
2017 Arena Football League season
The 2017 Arena Football League season is the 30th season in the history of the Arena Football League (AFL). Prior to the start of the season, the league
contracted to five teams. The 14 - game regular season began on April 7, 2017, when the two new teams, the Baltimore Brigade and the Washington Valor, faced off
in the Verizon Center, and ended on August 5, 2017, when the Tampa Bay Storm lost against the Philadelphia Soul.
</item 47>

<item 48>
Julio César Benítez
Julio César Benítez Amodeo (October 1, 1940 – April 6, 1968) was an Uruguayan footballer, known for his time in FC Barcelona from 1961 until his surprising
death in 1968.
</item 48>

<item 49>
Centro Social Deportivo Barber
Sport Voetbal Centro Social Deportivo Barber is a Curaçao football team located in WestPunt municipality Barber, and playing in the Curaçao League First
Division.
</item 49>

<item 50>
Kalamazoo Kingdom
Kalamazoo Kingdom were an American soccer team, founded in 1996. The team was a member of the United Soccer Leagues Premier Development League (PDL), the fourth
tier of the American Soccer Pyramid, until 2006, when the team left the league and the franchise was terminated.
</item 50>

<item 51>
Frank Campos
Born in Havana, Campos played in organized baseball for nine seasons (1944–1945; 1948–1954). He made his debut with Washington after winning the 1951 batting
championship of the Class B Tri-State League, batting .368 with 177 hits. In his debut game for the Senators on September 11, 1951, Campos doubled in his first
MLB at bat off Howie Judson of the Chicago White Sox. He continued his hot streak by racking up four multi-hit games in his next seven Major League appearances,
and batted .423 with 11 hits in 26 at bats during his September trial.
</item 51>

<item 52>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 52>

<item 53>
David Beckham
As the summer 2003 transfer window approached, Manchester United appeared keen to sell Beckham to Barcelona and the two clubs even announced that they reached a
deal for Beckham's transfer, but instead he joined reigning Spanish champions Real Madrid for €37 million on a four-year contract. Beckham was the latest
signing in the Galácticos era of global stars signed by club president Florentino Pérez every summer. The news came as a bitter blow to the newly elected
Barcelona president Joan Laporta, who based much of his presidential campaign on signing Beckham. Though announced in mid-June, the transfer was completed on 1
July 2003, making him the third Englishman to play for the club, after Laurie Cunningham and Steve McManaman. Following a successful medical on 2 July, Beckham
was unveiled in front of 500 accredited journalists from 25 countries at Real's basketball facility, where he was handed the famous white shirt by club legend
Alfredo Di Stéfano. Although Beckham had worn the number seven shirt for Manchester United and England, he was unable to wear it at Madrid as it was assigned to
club captain Raúl.
</item 53>

<item 54>
Sergio Villanueva
Sergio Villanueva (born 21 September 1988 in Guadalajara, Jalisco, Mexico) is a Mexican professional boxer in the Featherweight division. Villanueva is promoted
by current WBC Champion, Mexican Saúl Álvarez' company Canelo Promotions.
</item 54>

<item 55>
Joe Szekely
Born in Cleveland, Ohio, Szekely attended Baylor University; he threw and batted right-handed, stood tall and weighed . His son, Joe Szekely, a catcher in minor
league baseball from 1982 to 1992, is a longtime minor league manager and instructor who spent the 2011 season as a coach in the Tampa Bay Rays' organization.
</item 55>

<item 56>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 56>

<item 57>
David Beckham
By Christmas 2004, with the team sitting in second position in the league, García Remón was dismissed, and Vanderlei Luxemburgo became the new head coach.
However, the well-travelled Brazilian failed to inspire the team to the title as Real again finished the season in second position. On 3 December 2005, Beckham
was sent off for the third time that season in a league match against Getafe CF. A day later Luxemburgo was sacked and was replaced by Juan Ramón López Caro. By
the end of that season, Beckham led La Liga in number of assists.
</item 57>

<item 58>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 58>

<item 59>
Preki
Louis Storm. He played two seasons in St. Louis before being bought by Everton manager Howard Kendall for GBP 100,000 in the summer of 1992 following a trial.
He made 53 appearances for the Blues, 28 of those as a substitute. In June 1994, Preki signed with the San Jose Grizzlies of the Continental Indoor Soccer
League where he rejoined Bob McNab from his Tacoma days. He played eight games, scoring sixteen goals, before returning to England in August 1994 to play for
Portsmouth. On July 5, 1995, the Grizzlies purchased Preki's contract from Portsmouth. He was the CISL's second leading scorer and league MVP.
</item 59>

<item 60>
Inter Club d'Escaldes
Inter Club d'Escaldes was founded in Escaldes-Engordany in 1991 and being founder member of Primera Divisió in 1995, the Premier League of Andorra. The club was
playing since then in the top flight until April 2015 when the team was relegated after finishing 8th in the regular league. The club returned in Primera
Divisió after two seasons, in May 2017.
</item 60>

<item 61>
Gerry Morielli
In 1978, Morielli signed with the Houston Hurricane of the North American Soccer League. He would play three seasons with the Hurricane. In the fall of 1978, he
began his indoor career with the Houston Summit of the Major Indoor Soccer League. The Summit drew most of its roster from the Hurricane. After two seasons with
the Summit, Morielli moved to the Baltimore Blast for one season before finishing his career with the Hartford Hellions.
</item 61>

<item 62>
David Bascome
David Bascome started his First Division soccer career at the age of 16 with North Village Rams in Bermuda. At 20 years of age, he signed his first professional
contract with the Harrisburg Heat of the National Professional Soccer League, USA. After 13 seasons of professional indoor soccer, Bascome won his first
Championship during his 2003–2004 campaign with the Baltimore Blast.
</item 62>

<item 63>
Preki
Born in Serbia, Preki played briefly for Red Star Belgrade in the old Yugoslav First League after coming from FK Čukarički Stankom where he played in their
youth team. In the summer of 1985, the Tacoma Stars head coach Bob McNab spotted Preki at an indoor tournament in Belgrade. McNab signed Preki. He played five
seasons for the Stars. During those years, he was a three-time First Team All Star, the 1988 and 1989 All Star Game MVP, led the league in assists in 1988 and
scoring in 1989 and was the 1989 MISL MVP. During the summer of 1989, Preki began to consider becoming a U.S. citizen and returning to the outdoor game in order
to make himself eligible for the U.S. national team. He played one season for Råslätts SK in Sweden in 1990. The Stars released Preki in July 1990 as part of a
salary reduction move. In August, he signed with the St. Louis Storm. He played two seasons in St.
</item 63>

<item 64>
List of La Liga top scorers
La Liga's all - time top goalscorer is Lionel Messi, who also holds the record for most goals scored in a season with 50 goals in 2011 - 12. Athletic Bilbao's
Telmo Zarra, who was the competition's all - time top scorer until 2014, was top scorer in six seasons between 1945 and 1953. Four other players -- Lionel
Messi, Real Madrid's Alfredo Di Stéfano, Quini of Sporting de Gijón and Barcelona, and Hugo Sánchez of Atlético Madrid and Real Madrid -- each finished as top
scorer in five seasons.
</item 64>

<item 65>
FC Barcelona
There is often a fierce rivalry between the two strongest teams in a national league, and this is particularly the case in La Liga, where the game between
Barcelona and Real Madrid is known as El Clásico. From the start of national competitions the clubs were seen as representatives of two rival regions in Spain:
Catalonia and Castile, as well as of the two cities. The rivalry reflects what many regard as the political and cultural tensions felt between Catalans and the
Castilians, seen by one author as a re-enactment of the Spanish Civil War.
</item 65>

<item 66>
Armando Robles
Armando "Chato" Robles (born January 9, 1978 in Guadalajara, Jalisco, Mexico) is a Mexican boxer in the Welterweight division and is the current Mexican
National Light Welterweight Champion.
</item 66>

<item 67>
Real Madrid CF
Real Madrid Club de Fútbol (Spanish pronunciation: [reˈal maˈðɾið ˈkluβ ðe ˈfuðβol] (listen), meaning Royal Madrid Football Club), commonly referred to as Real
Madrid, is a Spanish professional football club based in Madrid.
</item 67>

<item 68>
Jorge Posada
Jorge Rafael Posada Villeta (born August 17, 1971) is a Puerto Rican former professional baseball catcher who played 17 seasons in Major League Baseball (MLB)
for the New York Yankees. Posada produced strong offensive numbers for his position, recording a .273 batting average, 275 home runs, and 1,065 runs batted in
(RBIs) during his career. A switch hitter, Posada was a five-time All-Star, won five Silver Slugger Awards, and was on the roster for four World Series
championship teams.
</item 68>

<item 69>
Steve Bell (soccer)
Steve Bell (born January 7, 1975) is a retired American soccer midfielder who played professionally in the Continental Indoor Soccer League and USL A-League. He
is a play-by-play soccer broadcaster and sideline reporter for the Fox Soccer Channel.
</item 69>

<item 70>
Raúl Pérez Varela
Raúl Pérez Varela (born 16 August 1925, date of death unknown) was an Argentine former basketball player who competed in the 1952 Summer Olympics.
</item 70>

<item 71>
José Cancela
After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft, but dealt to the Colorado Rapids in April of the following year in
exchange for a Youth International slot to be held by Toronto until 2009. He was waived by the Rapids before the 2008 season.
</item 71>

<item 72>
Premier League
Premier League Founded 20 February 1992 Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number of teams 20 Level on pyramid
Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA Champions League UEFA Europa League
Current champions Chelsea (5th title) (2016 -- 17) Most championships Manchester United (13 titles) TV partners Sky Sports and BT Sport (live matches) Sky
Sports and BBC (highlights) Website premierleague.com 2017 -- 18 Premier League
</item 72>

<item 73>
Exhibition game
The Arena Football League briefly had a two-game exhibition season in the early 2000s, a practice that ended in 2003 with a new television contract. Exhibition
games outside of a structured season are relatively common among indoor American football leagues; because teams switch leagues frequently at that level of
play, it is not uncommon to see some of the smaller leagues schedule exhibition games against teams that are from another league, about to join the league as a
probational franchise, or a semi-pro outdoor team to fill holes in a schedule.
</item 73>

<item 74>
Silvio Vella
Silvio Vella (born 8 February 1967 in Toronto) was a professional footballer who played for Rabat Ajax and Hibernians as a defender. He is currently the head
coach of Rabat Ajax.
</item 74>

<item 75>
1942–43 AHL season
The 1942–43 AHL season was the seventh season of the American Hockey League. Seven teams played 56 games each in the schedule, while an eighth team, the New
Haven Eagles ceased operations 32 games into the season, in January 1943. The Buffalo Bisons won the F. G. "Teddy" Oke Trophy as the Western Division champions,
and their first Calder Cup as league champions.
</item 75>

<item 76>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 76>

<item 77>
El Clásico
El Clásico Team kits -- Real Madrid in white, Barcelona in blue and red Locale Spain Teams Barcelona Real Madrid Latest meeting Barcelona 5 -- 1 Real Madrid La
Liga (28 October 2018) Next meeting Real Madrid v. Barcelona La Liga (3 March 2019) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics
Meetings total Competitive matches: 238 Exhibition matches: 34 Total matches: 272 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona
(20) Total matches: Barcelona (113) Most player appearances Manolo Sanchís (43) Top scorer Lionel Messi (26) Largest victory Real Madrid 11 -- 1 Barcelona Copa
del Rey (19 June 1943)
</item 77>

<item 78>
West Dallas Kings
West Dallas Kings were an American soccer team, founded in 2001 by Michael Gordon, Reagan Angell, and David Angell, who were members of the United Soccer
Leagues Premier Development League (PDL), the fourth tier of the American Soccer Pyramid, for only one season. Coached by Jim Benedek.
</item 78>

<item 79>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 79>

<item 80>
Pittsburgh Condors
The Pittsburgh Condors were a professional basketball team in the original American Basketball Association. Originally called the Pittsburgh Pipers, they were a
charter franchise of the ABA and captured the first league title. The team played their home games in Pittsburgh's Civic Arena.
</item 80>

<item 81>
FC Barcelona
Barcelona Full name Futbol Club Barcelona Nickname (s) Barça or Blaugrana (team) Culés or Barcelonistas (supporters) Blaugranes or Azulgranas (supporters) Short
name FCB Founded 29 November 1899; 117 years ago (1899 - 11 - 29) as Foot - Ball Club Barcelona Ground Camp Nou Ground Capacity 99,354 President Josep Maria
Bartomeu Coach Ernesto Valverde League La Liga 2016 -- 17 La Liga, 2nd Website Club website Home colours Away colours Third colours Current season
</item 81>

<item 82>
California Golden Seals
The California Golden Seals were a professional ice hockey club that competed in the National Hockey League (NHL) from 1967 to 1976. Initially named the
California Seals, the team was renamed the Oakland Seals partway through the 1967–68 season (on December 8, 1967) and then to the California Golden Seals in
1970, after two games as the Bay Area Seals. The Seals were one of six teams added to the league as part of the 1967 NHL expansion. Based in Oakland,
California, they played their home games at the Oakland–Alameda County Coliseum Arena. The Seals were never successful at the gate, qualifying for the
postseason in only two of their nine seasons and failing to obtain a winning record in each, and eventually moved to Cleveland to become the Cleveland Barons in
1976. They are the only franchise from the 1967 expansion to not reach the Stanley Cup Finals.
</item 82>

<item 83>
FC Barcelona
On 4 January 2016, Barcelona's transfer ban ended. The same day, they registered 77 players across all categories and ages, and both last summer signings Arda
Turan and Aleix Vidal became eligible to play with the first team. On 10 February, qualifying for the sixth Copa del Rey final in the last eight seasons, Luis
Enrique’s Barcelona broke the club's record of 28 consecutive games unbeaten in all competitions set by Guardiola’s team in the 2010–11 season, with a 1–1 draw
with Valencia in the second leg of the 2015–16 Copa del Rey.
</item 83>

<item 84>
Montreal Expos
Immediately after the minor league Triple - A Montreal Royals folded in 1960, political leaders in Montreal sought an MLB franchise, and when the National
League evaluated expansion candidates for the 1969 season, it awarded a team to Montreal. Named after the Expo 67 World's Fair, the Expos originally played at
Jarry Park Stadium before moving to Olympic Stadium in 1977. The Expos failed to post a winning record in any of their first ten seasons. The team won its only
division title in the strike - shortened 1981 season, but lost the 1981 National League Championship Series (NLCS) to the Los Angeles Dodgers. The team was sold
in 1991 by its majority, founding owner, Charles Bronfman, to a consortium headed by Claude Brochu. Felipe Alou was promoted to the team's field manager in
1992, becoming MLB's first Dominican - born manager. He led the team to four winning seasons, including 1994, where the Expos had the best record in baseball
before a players' strike ended the season. Alou became the Expos leader in games managed (1409).
</item 84>

<item 85>
FC Barcelona
Barcelona won the treble in the 2014–2015 season, winning La Liga, Copa del Rey and UEFA Champions League titles, and became the first European team to have won
the treble twice. On 17 May, the club clinched their 23rd La Liga title after defeating Atlético Madrid. This was Barcelona's seventh La Liga title in the last
ten years. On 30 May, the club defeated Athletic Bilbao in the Copa del Rey final at Camp Nou. On 6 June, Barcelona won the UEFA Champions League final with a
3–1 win against Juventus, which completed the treble, the club's second in 6 years. Barcelona's attacking trio of Messi, Suárez and Neymar, dubbed MSN, scored
122 goals in all competitions, the most in a season for an attacking trio in Spanish football history.
</item 85>

<item 86>
José Quirante
He played for FC Barcelona and Real Madrid. When playing for Real, he did not give up his attachment to Barcelona. He was the first footballer to play for the
two rivals.
</item 86>

<item 87>
Alejandro Llorente y Lannas
Alejandro Llorente y Lannas (Cádiz, Spain, 1814 – Madrid, Spain, 30 December 1901) was a Spanish politician, writer, journalist and historian who served as
Minister of State in 1864, in a cabinet headed by Ramón María Narváez, 1st Duke of Valencia. He was a Knight of the Golden Fleece and Knight Grand Cross of the
Order of Charles III.
</item 87>

<item 88>
Durham Bulls
The Durham Bulls are a professional minor league baseball team that currently plays in the International League. The Bulls play their home games at Durham Bulls
Athletic Park in the downtown area of Durham, North Carolina. Durham Bulls Athletic Park is often called the "DBAP" or "D-Bap". The Bulls are the Triple-A
affiliate of the Tampa Bay Rays. Established in 1902 as the Durham Tobacconists and disbanded many times over the years, the Bulls became internationally famous
following the release of the 1988 movie "Bull Durham" starring Kevin Costner, Tim Robbins, and Susan Sarandon.
</item 88>

<item 89>
Oscar Taveras
On May 31, 2014, Taveras homered in his major league debut against the San Francisco Giants and went on to hit .239 in 80 regular season games, playing mostly
right field. He also hit a game-tying home run in Game 2 of the 2014 National League Championship Series against the Giants. On October 26, 2014, he died in a
car accident in the Dominican Republic shortly after the Cardinals were eliminated from the playoffs.
</item 89>

<item 90>
Julio César Vásquez
Julio César Vásquez (born July 13, 1965 in Santa Fe, Argentina) is an Argentine retired professional boxer best known to have held a WBA junior middleweight
title.
</item 90>

<item 91>
Mississauga Power
The Mississauga Power were a Canadian professional basketball team based in Mississauga, Ontario, that competed in the National Basketball League of Canada
(NBL). Established in as the Oshawa Power, they played in the Central Division. The Oshawa team began play in the inaugural NBL Canada season, along with the
London Lightning, Moncton Miracles, and Summerside Storm and three Premier Basketball League (PBL) teams.
</item 91>

<item 92>
José Enrique Varela
José Enrique Varela Iglesias, 1st Marquis of San Fernando de Varela (April 17, 1891 – March 24, 1951) was a Spanish military officer noted for his role as a
Nationalist commander in the Spanish Civil War.
</item 92>

<item 93>
Bae Hae-min
He began his club career in South Korea with K-League side FC Seoul. He made his debut in the Hauzen Cup, a league cup competition operated by the K-League, in
May 2008 however he moved on loan to Czech Republic side FK Viktoria Žižkov later that year. Bae made his regular league debut for FC Seoul in May 2011 in a
home game against Gyeongnam FC when he came on as a substitute. He would go on to make two further substitute appearances in the league as well as a start in
the league cup competition that season before he left the club.
</item 93>

<item 94>
1998 Milwaukee Brewers season
The Milwaukee Brewers' 1998 season was the first season for the franchise as a member of the National League. The Brewers finished in fifth in the NL Central,
28 games behind the Houston Astros, with a record of 74 wins and 88 losses. Before the 1998 regular season began, two new teams -- the Arizona Diamondbacks and
Tampa Bay Devil Rays -- were added by Major League Baseball. This resulted in the American League and National League having fifteen teams. However, in order
for MLB officials to continue primarily intraleague play, both leagues would need to carry a number of teams that was divisible by two, so the decision was made
to move one club from the AL Central to the NL Central.
</item 94>

<item 95>
Ottawa Champions
The Ottawa Champions Baseball Club (French: Les Champions d'Ottawa) is a professional baseball team based in Ottawa, Ontario, Canada. The Champions made their
debut as a member of the Canadian American Association of Professional Baseball (Can - Am League) in 2015. They won their first league championship in 2016
defeating the Rockland Boulders 3 - 2 after being down 2 - 0 in the series, winning game 5, 3 - 1 with a complete game win by Austin Chrismon. They play their
home games at Raymond Chabot Grant Thornton Park. The Champions mascot is Champ.
</item 95>

<item 96>
Southern Football League
For the 1979–80 season, thirteen Premier Division clubs joined the newly formed Alliance Premier League. The Premier Division and Division One were subsequently
merged, and two regional divisions formed.
</item 96>

<item 97>
Alain Gustave
Alain Gustave (born October 5, 1986) is a Haitian soccer player who currently plays for Sevilla FC Puerto Rico of the Puerto Rico Soccer League. He also plays
for the Haiti national football team.
</item 97>

<item 98>
Asturias Forum
On February 12, 2015, Francisco Álvarez-Cascos surprisingly announced he would not stand again as Asturias Forum's candidate and resigned to the presidency of
the party. Álvarez-Cascos was succeeded by Cristina Coto, while he went on to become the party's secretary-general.
</item 98>

<item 99>
Arena Football League
Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden
in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at
the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by
a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
</item 99>

<item 100>
Vermont Lady Voltage
Vermont Lady Voltage was a professional American women’s soccer team, founded in 2005, which is a member of the United Soccer Leagues W-League. Voltage played
in the Northern Division of the Central Conference. They play their home games at the Collins-Perley Sports Complex in the city of St. Albans, Vermont, 27 miles
north of the state's largest city, Burlington. The team's colors are black and white, and gold and blue. The team was a sister organization of the men's Vermont
Voltage team, which plays in the USL Premier Development League.
</item 100>
=== END ITEM id=4a31903c2e2f5f78 ===

=== ITEM id=dc230b08b588193f ===
Gold sentences and facts:
Sentence 0: Physics of the Future: How Science Will Shape Human Destiny and Our Daily Lives by the Year 2100 is a 2011 book by theoretical physicist Michio Kaku, author of "Hyperspace" and "Physics of the Impossible". In it Kaku speculates about possible future technological development over the next 100 years. He interviews notable scientists about their fields of research and lays out his vision of coming developments in medicine, computing, artificial intelligence, nanotechnology, and energy production. The book was on the New York Times Bestseller List for five weeks.
  Fact 0.0: Physics of the Future: How Science Will Shape Human Destiny and Our Daily Lives by the Year 2100 is a 2011 book.
  Fact 0.1: Physics of the Future is by theoretical physicist Michio Kaku.
  Fact 0.2: Michio Kaku is the author of 'Hyperspace'.
  Fact 0.3: Michio Kaku is the author of 'Physics of the Impossible'.
  Fact 0.4: In Physics of the Future, Michio Kaku speculates about possible future technological development over the next 100 years.
  Fact 0.5: In Physics of the Future, Michio Kaku interviews notable scientists about their fields of research.
  Fact 0.6: In Physics of the Future, Michio Kaku lays out his vision of coming developments in medicine, computing, artificial intelligence, nanotechnology, and energy production.
  Fact 0.7: Physics of the Future was on the New York Times Bestseller List for five weeks.
Sentence 1: Parallel Worlds: A Journey Through Creation, Higher Dimensions, and the Future of the Cosmos is a popular science book by Michio Kaku first published in 2004.
  Fact 1.0: Parallel Worlds: A Journey Through Creation, Higher Dimensions, and the Future of the Cosmos is a popular science book by Michio Kaku.
  Fact 1.1: Parallel Worlds was first published in 2004.

Retrieved items:
<item 1>
Iain R. Edgar
Iain Edgar (born 1948) is a social anthropologist at Durham University. He is a leading expert in the field of dreams and dreaming, and a specialist in altered
states of consciousness and mental health. Starting his career in social work, Edgar received a PhD from the University of Keele, where he studied under Ronnie
Frankenberg. His thesis "Dreamwork, Anthropology and the Caring Professions: A Cultural Approach to Dreamwork" discusses a wide range of psychodynamic
possibilities and develops a method to work with dreams within a professional care environment.
</item 1>

<item 2>
John von Neumann
Von Neumann founded the field of continuous geometry. It followed his path-breaking work on rings of operators. In mathematics, continuous geometry is an
analogue of complex projective geometry, where instead of the dimension of a subspace being in a discrete set 0, 1, ..., n, it can be an element of the unit
interval [0,1]. Von Neumann was motivated by his discovery of von Neumann algebras with a dimension function taking a continuous range of dimensions, and the
first example of a continuous geometry other than projective space was the projections of the hyperfinite type II factor.
</item 2>

<item 3>
Victor Heck
Victor Heck (born David Nordhaus, July 20, 1967 in St. Louis, Missouri) is an American editor and horror fiction author whose novels and short stories are
published under his pen name. He is the former owner/operator of DarkTales Publications. In 1999, Heck’s "The Asylum Volume 1: The Psycho Ward" was nominated
for the British Fantasy Award for Best Anthology.
</item 3>

<item 4>
Philip Hallie
Philip Paul Hallie (1922–1994) was an author, philosopher and professor at Wesleyan University for 32 years. During World War II he served in the US Army. His
degrees were from Harvard, Oxford (where he was a Rhodes Scholar at Jesus College from 1949 to 1951) and Grinnell College.
</item 4>

<item 5>
Parallel Worlds (book)
Parallel Worlds: A Journey Through Creation, Higher Dimensions, and the Future of the Cosmos is a popular science book by Michio Kaku first published in 2004.
</item 5>

<item 6>
Darko Suvin
He is best known for several major works of criticism and literary history devoted to science fiction. He was editor of "Science-Fiction Studies" (later
respelled as "Science Fiction Studies") from 1973 to 1980. After his retirement from McGill in 1999, he has lived in Lucca, Italy. He is a Fellow of the Royal
Society of Canada (Academy of Humanities and Social Sciences).
</item 6>

<item 7>
Fictional universe of Harry Potter
The fictional universe of British author J.K. Rowling's Harry Potter series of fantasy novels comprises two distinct societies: the Wizarding World and the
Muggle world. In the novels, the Muggle world is the world inhabited by the non-magical majority, with which the Wizarding world exists coextensively, albeit
mostly remaining hidden from the non-magical humans. The plot of the series is set in 1990s Britain, but in a veiled and separate shadow society wherein magic
is commonly used and practised, and those who can use it live in self - enforced seclusion, hiding their abilities from the rest of the world. The term
``Wizarding World ''refers to the global wizard community that lives hidden in parallel with the Muggle world; the different terms refer to different
communities within the same area rather than separate planets or worlds. Any new works taking place in this universe are released under the`` J.K. Rowling's
Wizarding World'' brand.
</item 7>

<item 8>
Alfred North Whitehead
Whitehead has had some influence on philosophy of business administration and organizational theory. This has led in part to a focus on identifying and
investigating the effect of temporal events (as opposed to static things) within organizations through an “organization studies” discourse that accommodates a
variety of 'weak' and 'strong' process perspectives from a number of philosophers. One of the leading figures having an explicitly Whiteheadian and
panexperientialist stance towards management is Mark Dibben, who works in what he calls "applied process thought" to articulate a philosophy of management and
business administration as part of a wider examination of the social sciences through the lens of process metaphysics. For Dibben, this allows "a comprehensive
exploration of life as perpetually active experiencing, as opposed to occasional – and thoroughly passive – happening." Dibben has published two books on
applied process thought, Applied Process Thought I: Initial Explorations in Theory and Research (2008), and Applied Process Thought II: Following a Trail Ablaze
(2009), as well as other papers in this vein in the fields of philosophy of management and business ethics.
</item 8>

<item 9>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 9>

<item 10>
Physics of the Future
Physics of the Future: How Science Will Shape Human Destiny and Our Daily Lives by the Year 2100 is a 2011 book by theoretical physicist Michio Kaku, author of
"Hyperspace" and "Physics of the Impossible". In it Kaku speculates about possible future technological development over the next 100 years. He interviews
notable scientists about their fields of research and lays out his vision of coming developments in medicine, computing, artificial intelligence,
nanotechnology, and energy production. The book was on the New York Times Bestseller List for five weeks.
</item 10>
=== END ITEM id=dc230b08b588193f ===
