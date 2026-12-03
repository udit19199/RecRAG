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

=== ITEM id=a9f877fb2e48ad5d ===
Gold sentences and facts:
Sentence 0: Dick's Sporting Goods Park, also known as DSG Park, is a soccer-specific stadium located in Commerce City, Colorado that is home to the Colorado Rapids men's professional soccer team. The stadium seats up to 18,061 people for soccer matches, but can accommodate up to 19,734 for special soccer events and 27,000 for concerts. It became the third home venue for the Rapids upon its opening in 2007. Sitting at just over 5,200 feet above sea level, the stadium has the highest elevation of any stadium regularly used by MLS teams.
  Fact 0.0: Dick's Sporting Goods Park, also known as DSG Park, is a soccer-specific stadium located in Commerce City, Colorado.
  Fact 0.1: Dick's Sporting Goods Park is home to the Colorado Rapids men's professional soccer team.
  Fact 0.2: Dick's Sporting Goods Park seats up to 18,061 people for soccer matches.
  Fact 0.3: Dick's Sporting Goods Park can accommodate up to 19,734 people for special soccer events.
  Fact 0.4: Dick's Sporting Goods Park can accommodate up to 27,000 people for concerts.
  Fact 0.5: Dick's Sporting Goods Park became the third home venue for the Rapids upon its opening in 2007.
  Fact 0.6: Dick's Sporting Goods Park sits at just over 5,200 feet above sea level.
  Fact 0.7: Dick's Sporting Goods Park has the highest elevation of any stadium regularly used by MLS teams.
Sentence 1: The Colorado Rapids are an American professional soccer club based in the Denver suburb of Commerce City, Colorado. The Rapids compete in Major League Soccer (MLS) as a member of the Western Conference. The franchise began play in 1996 as one of the charter clubs in MLS.
  Fact 1.0: The Colorado Rapids are an American professional soccer club.
  Fact 1.1: The Colorado Rapids are based in the Denver suburb of Commerce City, Colorado.
  Fact 1.2: The Colorado Rapids compete in Major League Soccer (MLS).
  Fact 1.3: The Colorado Rapids are a member of the Western Conference.
  Fact 1.4: The Colorado Rapids franchise began play in 1996.
  Fact 1.5: The Colorado Rapids franchise was one of the charter clubs in MLS.

Retrieved items:
<item 1>
Nestor Morales Stadium
Nestor Morales Stadium is a baseball stadium in Humacao, Puerto Rico. The stadium, located at the Osvaldo Gil Bosch sports complex, is also used for soccer by
the Grises de Humacao double A baseball team and the Tornados de Humacao who play in the Puerto Rico Soccer League.
</item 1>

<item 2>
BC Lions
The BC Lions are a professional Canadian football team competing in the West Division of the Canadian Football League (CFL). Based in Vancouver, British
Columbia, the Lions play their home games at BC Place.
</item 2>

<item 3>
Heidelberger RK
The club is one of only two professional rugby clubs in Germany, the other being SC 1880 Frankfurt. The turn to professionalism in a sport otherwise fully
amateur in Germany was made possible through the support of Hans-Peter Wild, who owns a soft drink manufacturing business.
</item 3>

<item 4>
2005–06 SPHL season
The 2005–06 Southern Professional Hockey League season was the second season of the Southern Professional Hockey League. The regular season began October 21,
2005, and ended April 12, 2006, after a 56-game regular season and a six-team playoff. The Knoxville Ice Bears won their first SPHL championship.
</item 4>

<item 5>
Durham Bulls
The Durham Bulls are a professional minor league baseball team that currently plays in the International League. The Bulls play their home games at Durham Bulls
Athletic Park in the downtown area of Durham, North Carolina. Durham Bulls Athletic Park is often called the "DBAP" or "D-Bap". The Bulls are the Triple-A
affiliate of the Tampa Bay Rays. Established in 1902 as the Durham Tobacconists and disbanded many times over the years, the Bulls became internationally famous
following the release of the 1988 movie "Bull Durham" starring Kevin Costner, Tim Robbins, and Susan Sarandon.
</item 5>

<item 6>
Centro Social Deportivo Barber
Sport Voetbal Centro Social Deportivo Barber is a Curaçao football team located in WestPunt municipality Barber, and playing in the Curaçao League First
Division.
</item 6>

<item 7>
Sacramento Kings
The Sacramento Kings are an American professional basketball team based in Sacramento, California. The Kings compete in the National Basketball Association
(NBA) as a member of the Western Conference's Pacific Division. The Kings are the only team in the major professional North American sports leagues located in
Sacramento. The team plays its home games at the Golden 1 Center.
</item 7>

<item 8>
Chicago Cubs
The team played its first games in 1876 as a founding member of the National League (NL), eventually becoming known officially as the Chicago Cubs for the 1903
season. Officially, the Cubs are tied for the distinction of being the oldest currently active U.S. professional sports club, along with the Atlanta Braves,
which also began play in the NL in 1876 as the Boston Red Stockings (Major League Baseball does not officially recognize the National Association of
Professional Base Ball Players as a major league.)
</item 8>

<item 9>
Chicago Cubs
The Chicago White Stockings, (today's Chicago Cubs), began spring training in Hot Springs, Arkansas in 1886. President Albert Spalding (founder of Spalding
Sporting Goods) and player/manager Cap Anson brought their players to Hot Springs and played at the Hot Springs Baseball Grounds. The concept was for the
players to have training and fitness before the start of the regular season. After the White Stockings had a successful season in 1886, winning the National
League Pennant, other teams began bringing their players to "spring training".  The Chicago Cubs, St. Louis Browns, New York Yankees, St. Louis Cardinals,
Cleveland Spiders, Detroit Tigers, Pittsburgh Pirates, Cincinnati Reds, New York Highlanders, Brooklyn Dodgers and Boston Red Sox were among the early squads to
arrive. Whittington Park (1894) and later Majestic Park (1909) and Fogel Field (1912) were all built in Hot Springs specifically to host Major League teams.
</item 9>

<item 10>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 10>

<item 11>
Los Angeles Kings
The Los Angeles Kings are a professional ice hockey team based in Los Angeles. They are members of the Pacific Division of the Western Conference of the
National Hockey League (NHL). The team was founded on June 5, 1967, after Jack Kent Cooke was awarded an NHL expansion franchise for Los Angeles on February 9,
1966, becoming one of the six teams that began play as part of the 1967 NHL expansion. The Kings played their home games at The Forum in Inglewood, California,
a suburb of Los Angeles, for thirty - two years, until they moved to the Staples Center in Downtown Los Angeles at the start of the 1999 -- 2000 season.
</item 11>

<item 12>
Exhibition game
It also used to be commonplace to have a team play an exhibition against Minor League affiliates during the regular season, but worries of injuries to players,
along with travel issues, have made this very rare. Exhibitions between inter-city teams in different leagues, like Chicago's Crosstown Classic and New York's
Subway Series which used to be played solely as exhibitions for bragging rights are now blended into interleague play. The annual MLB All-Star Game, played in
July between players from AL teams and players from NL teams, was long considered an exhibition match, but as of 2003 this status was questioned because the
league whose team wins the All-Star game has been awarded home field advantage for the upcoming World Series.
</item 12>

<item 13>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 13>

<item 14>
Dolphins–Patriots rivalry
548 17 September 21, 2018 Gillette Stadium Patriots Patriots 38 -- 7 Patriots 13 -- 4 65,878
</item 14>

<item 15>
Kalamazoo Kingdom
Kalamazoo Kingdom were an American soccer team, founded in 1996. The team was a member of the United Soccer Leagues Premier Development League (PDL), the fourth
tier of the American Soccer Pyramid, until 2006, when the team left the league and the franchise was terminated.
</item 15>

<item 16>
Lincoln Financial Field
Lincoln Financial Field is the home stadium of the National Football League's champions Philadelphia Eagles and the Temple Owls football team of Temple
University. It has a seating capacity of 69,176. It is located in South Philadelphia on Pattison Avenue between 11th and South Darien streets, also alongside I
- 95 as part of the South Philadelphia Sports Complex. Many locals refer to the stadium simply as ``The Linc ''.
</item 16>

<item 17>
Southern California
Professional sports teams in Southern California include teams from the NFL (Los Angeles Rams, San Diego Chargers); NBA (Los Angeles Lakers, Los Angeles
Clippers); MLB (Los Angeles Dodgers, Los Angeles Angels of Anaheim, San Diego Padres); NHL (Los Angeles Kings, Anaheim Ducks); and MLS (LA Galaxy).
</item 17>

<item 18>
Dick's Sporting Goods Park
Dick's Sporting Goods Park, also known as DSG Park, is a soccer-specific stadium located in Commerce City, Colorado that is home to the Colorado Rapids men's
professional soccer team. The stadium seats up to 18,061 people for soccer matches, but can accommodate up to 19,734 for special soccer events and 27,000 for
concerts. It became the third home venue for the Rapids upon its opening in 2007. Sitting at just over 5,200 feet above sea level, the stadium has the highest
elevation of any stadium regularly used by MLS teams.
</item 18>

<item 19>
A League of Their Own
When World War II threatens to shut down Major League Baseball, candy magnate and Cubs owner Walter Harvey (Garry Marshall) persuades his fellow owners to
bankroll a women's league. Ira Lowenstein (David Strathairn) is put in charge, and Ernie Capadino (Jon Lovitz) is sent out to recruit players. Capadino attends
an industrial - league softball game in rural Oregon and likes what he sees in Dottie, the catcher for a local dairy's team. Dottie turns down Capadino's offer,
happy with her simple farm life while waiting for her husband Bob (Bill Pullman) to come back from the war. Her sister and teammate, Kit (Lori Petty), however,
is desperate to get away and make something of herself. Capadino is not impressed by Kit's hitting performance, but agrees to take her along if she can change
Dottie's mind. Dottie agrees, but only for her sister's sake.
</item 19>

<item 20>
Charlotte Rangers
The Charlotte Rangers, based in Port Charlotte, Florida, were an American minor league baseball team that existed from 1987 through 2002. The team played at
Charlotte County Stadium as a Class A Florida State League affiliate of the Texas Rangers, who at the time made their spring training base in Port Charlotte.
</item 20>

<item 21>
Boston Red Sox
The Boston Red Sox are an American professional baseball team based in Boston, Massachusetts. The Red Sox compete in Major League Baseball (MLB) as a member
club of the American League (AL) East division. The Red Sox have won eight World Series championships and have played in twelve. Founded in 1901 as one of the
American League's eight charter franchises, the Red Sox 'home ballpark has been Fenway Park since 1912. The ``Red Sox ''name was chosen by the team owner, John
I. Taylor, around 1908, following the lead of previous teams that had been known as the`` Boston Red Stockings'', including the forerunner of the Atlanta
Braves.
</item 21>

<item 22>
Little League World Series
The Little League Baseball World Series is an annual baseball tournament in the eastern United States for children aged 11 to 13 years old. Originally called
the National Little League Tournament, it was later renamed for the World Series in Major League Baseball. The Series was first held 70 years ago in 1947 and is
held every August in South Williamsport, Pennsylvania. (Although the postal address of the organization is in Williamsport, the Series itself is played at
Howard J. Lamade Stadium and Volunteer Stadium at the Little League headquarters complex in South Williamsport.)
</item 22>

<item 23>
Cleveland Indians
The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club
of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in
Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along
with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all
30 current Major League teams.
</item 23>

<item 24>
Hamburg Sea Devils
The Hamburg Sea Devils were an American football team that played in NFL Europa from 2005 to 2007. They played their home games at Hamburg's Volksparkstadion
(also home to the German football team Hamburger SV). They played their first game on 2 April 2005 losing 24–23 to the Cologne Centurions (who were the newest
NFL Europe franchise before the Sea Devils). The Sea Devils' first win came in Week 3 of the 2005 season, with a 31–24 home victory over the then-struggling
Rhein Fire.
</item 24>

<item 25>
Sports in the United States
Sports in the United States are an important part of American culture. Based on revenue, the four major professional sports leagues in the United States are
Major League Baseball (MLB), the National Basketball Association (NBA), the National Football League (NFL), and the National Hockey League (NHL). The market for
professional sports in the United States is roughly $69 billion, roughly 50% larger than that of all of Europe, the Middle East, and Africa combined. Major
League Soccer (MLS) is sometimes included in a ``top five ''of leagues of the country. All four enjoy wide - ranging domestic media coverage and are considered
the preeminent leagues in their respective sports in the world, although American football does not have a substantial following in other nations. Three of
those leagues have teams that represent Canadian cities, and all four are the most financially lucrative sports leagues of their sport. American football is the
most popular sport in the United States followed by basketball, baseball, and soccer. Tennis, golf, wrestling, auto racing, arena football, field lacrosse, box
lacrosse and volleyball are also popular sports in the country.
</item 25>

<item 26>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 26>

<item 27>
Jon Gray
Jonathan Charles Gray (born November 5, 1991) is an American professional baseball pitcher for the Colorado Rockies of Major League Baseball (MLB). The Rockies
chose Gray with the third pick in the 2013 MLB draft, and he made his MLB debut in 2015. Gray previously attended Eastern Oklahoma State College and the
University of Oklahoma, where he played college baseball.
</item 27>

<item 28>
A League of Their Own
In 1988, Dottie Hinson (Geena Davis) attends the opening of the new All - American Girls Professional Baseball League (AAGPBL) exhibit at the Baseball Hall of
Fame. She sees many of her former teammates and friends, prompting a flashback to 1943.
</item 28>

<item 29>
Daejeon Hanbat Baseball Stadium
The Daejeon Hanbat Baseball Stadium, also known as the Hanwha Life Insurance Eagles Park due to sponsorship reasons, is a baseball park in Daejeon, South Korea.
The stadium is located in southern skirt of Daejeon, vicinity of Daejeon Station. Located in Daejeon Hanbat Sports Complex with other main sports facilities in
Daejeon, it is currently used as home of Hanwha Eagles of Korea Professional Baseball League.
</item 29>

<item 30>
Montreal Expos
Immediately after the minor league Triple - A Montreal Royals folded in 1960, political leaders in Montreal sought an MLB franchise, and when the National
League evaluated expansion candidates for the 1969 season, it awarded a team to Montreal. Named after the Expo 67 World's Fair, the Expos originally played at
Jarry Park Stadium before moving to Olympic Stadium in 1977. The Expos failed to post a winning record in any of their first ten seasons. The team won its only
division title in the strike - shortened 1981 season, but lost the 1981 National League Championship Series (NLCS) to the Los Angeles Dodgers. The team was sold
in 1991 by its majority, founding owner, Charles Bronfman, to a consortium headed by Claude Brochu. Felipe Alou was promoted to the team's field manager in
1992, becoming MLB's first Dominican - born manager. He led the team to four winning seasons, including 1994, where the Expos had the best record in baseball
before a players' strike ended the season. Alou became the Expos leader in games managed (1409).
</item 30>

<item 31>
2017 Arena Football League season
The 2017 Arena Football League season is the 30th season in the history of the Arena Football League (AFL). Prior to the start of the season, the league
contracted to five teams. The 14 - game regular season began on April 7, 2017, when the two new teams, the Baltimore Brigade and the Washington Valor, faced off
in the Verizon Center, and ended on August 5, 2017, when the Tampa Bay Storm lost against the Philadelphia Soul.
</item 31>

<item 32>
Major League Baseball schedule
The Major League Baseball (MLB) season schedule consists of 162 games for each of the 30 teams in the American League (AL) and National League (NL), played over
approximately six months -- a total of 2,430 games, plus the postseason. The regular season runs from late March / early April to late September / early
October, followed by the postseason which can run to early November. The season begins with the official Opening Day, and, as of 2018, runs 261⁄2 weeks through
the last Sunday of September or first Sunday of October. One or more International Opener games may be scheduled outside the United States before the official
Opening Day. It is possible for a given team to play a maximum of 20 games in the postseason in a given year, provided the team is a wild card and advances to
each of the Division Series, Championship Series, and World Series with each series going the distance (5 games in the Division Series, 7 games in the League
Championship Series / World Series).
</item 32>

<item 33>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 33>

<item 34>
Gillette Stadium
Gillette Stadium is a stadium located in Foxborough, Massachusetts, 28 miles (45 km) southwest of downtown Boston and 20 miles (32 km) northeast of downtown
Providence, Rhode Island. It serves as the home stadium and administrative offices for both the NFL's New England Patriots football franchise and MLS's New
England Revolution soccer team. In 2012, it also became the home stadium for the football program of the University of Massachusetts (UMass), while on - campus
Warren McGuirk Alumni Stadium was undergoing renovations. Gillette will continue to host higher attended home games.
</item 34>

<item 35>
Southern Football League
For the 1979–80 season, thirteen Premier Division clubs joined the newly formed Alliance Premier League. The Premier Division and Division One were subsequently
merged, and two regional divisions formed.
</item 35>

<item 36>
Andy Roddick
In 2015, Roddick played for the Austin Aces in World Team Tennis. This was his eighth season in World Team Tennis and the fifth team for which he has played. He
was also the 2015 Champion of the QQQ Champions Series; a feat that he repeated again in 2017.
</item 36>

<item 37>
Gerry Morielli
In 1978, Morielli signed with the Houston Hurricane of the North American Soccer League. He would play three seasons with the Hurricane. In the fall of 1978, he
began his indoor career with the Houston Summit of the Major Indoor Soccer League. The Summit drew most of its roster from the Hurricane. After two seasons with
the Summit, Morielli moved to the Baltimore Blast for one season before finishing his career with the Hartford Hellions.
</item 37>

<item 38>
Arena Football League
Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden
in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at
the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by
a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
</item 38>

<item 39>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 39>

<item 40>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 40>

<item 41>
Exhibition game
The Arena Football League briefly had a two-game exhibition season in the early 2000s, a practice that ended in 2003 with a new television contract. Exhibition
games outside of a structured season are relatively common among indoor American football leagues; because teams switch leagues frequently at that level of
play, it is not uncommon to see some of the smaller leagues schedule exhibition games against teams that are from another league, about to join the league as a
probational franchise, or a semi-pro outdoor team to fill holes in a schedule.
</item 41>

<item 42>
List of current Major League Baseball stadiums
The newest Major League Baseball (MLB) ballpark is SunTrust Park in Cumberland, Georgia, home of the Atlanta Braves, which opened for the 2017 season. Fenway
Park in Boston, home of the Boston Red Sox, is the oldest, having opened in 1912.
</item 42>

<item 43>
Ottawa Champions
The Ottawa Champions Baseball Club (French: Les Champions d'Ottawa) is a professional baseball team based in Ottawa, Ontario, Canada. The Champions made their
debut as a member of the Canadian American Association of Professional Baseball (Can - Am League) in 2015. They won their first league championship in 2016
defeating the Rockland Boulders 3 - 2 after being down 2 - 0 in the series, winning game 5, 3 - 1 with a complete game win by Austin Chrismon. They play their
home games at Raymond Chabot Grant Thornton Park. The Champions mascot is Champ.
</item 43>

<item 44>
Super Bowl XXXII
Super Bowl XXXII was an American football game played between the National Football Conference (NFC) champion Green Bay Packers (who were defending their Super
Bowl XXXI championship) and the American Football Conference (AFC) champion Denver Broncos to decide the National Football League (NFL) champion for the 1997
season. The Broncos defeated the Packers by the score of 31–24. The game was played on January 25, 1998 at Qualcomm Stadium in San Diego, California, the second
time that the Super Bowl was held in that city. Super Bowl XXXII also made Qualcomm Stadium the only stadium in history to have the Super Bowl and the World
Series in the same year.
</item 44>

<item 45>
Isotopes Park
Isotopes Park is a minor league baseball stadium located in Albuquerque, New Mexico and is the home field of the Albuquerque Isotopes of the Pacific Coast
League, the Triple-A affiliate of the Colorado Rockies. The facility was also previously used by the baseball program of the University of New Mexico. The
stadium also hosts New Mexico United, an expansion team in the United Soccer League that began play in 2019.
</item 45>

<item 46>
Sports in the New York metropolitan area
At Madison Square Garden, New Yorkers can watch the New York Knicks play NBA basketball, while the New York Liberty play in the WNBA. The Barclays Center in
Brooklyn is home to the Brooklyn Nets NBA basketball team. The Nets began playing in Brooklyn in 2012, the first major professional sports team to play in the
historic borough in half a century. Before the merger of the defunct American Basketball Association with the NBA during the 1976 -- 1977 season, the New York
Nets, who shared the same home stadium (Nassau Veterans Memorial Coliseum) on Long Island with the NHL's New York Islanders, were a two - time champion in the
ABA and starred the famous Hall of Fame forward Julius Erving. During the first season of the merger (1976 -- 77), the Nets continued to play on Long Island,
although Erving's contract had by then been sold to the Philadelphia 76ers. The Nets transferred to New Jersey then next season and became known as the New
Jersey Nets, and later moved to Brooklyn prior to the 2012 -- 2013 NBA season.
</item 46>

<item 47>
Washington Nationals
The Washington Nationals are a professional baseball team based in Washington, D.C.. The Nationals compete in Major League Baseball (MLB) as a member club of
the National League (NL) East division. From 2005 to 2007, the team played in RFK Stadium; since 2008 their home stadium has been Nationals Park on South
Capitol Street in Southeast D.C., near the Anacostia River.
</item 47>

<item 48>
Montreal Impact
The Montreal Impact () is a Canadian professional soccer team based in Montreal, Quebec. The Impact competes as a member of the Eastern Conference in Major
League Soccer (MLS). The team began play in 2012 as an expansion team of the league, being the league's third Canadian club, and replaced the North American
Soccer League team of the same name.
</item 48>

<item 49>
Washington Capitals
The Washington Capitals are a professional ice hockey team based in Washington, D.C. They are members of the Metropolitan Division of the Eastern Conference of
the National Hockey League (NHL). The Capitals are owned by Monumental Sports & Entertainment, headed by Ted Leonsis. From 1974 to 1997 the Capitals played
their home games at the Capital Centre, in Landover, Maryland (a suburb of Washington, D.C.). In 1997 the team moved to the arena now called Capital One Arena,
their present home arena in Washington, D.C.
</item 49>

<item 50>
Lambeau Field
Lambeau Field is an outdoor athletic stadium in the north central United States, located in Green Bay, Wisconsin. The home field of the Green Bay Packers of the
National Football League (NFL), it opened in 1957 as City Stadium, replacing the original City Stadium at East High School as the Packers' home field.
Informally known as New City Stadium for its first eight seasons, it was renamed in August 1965 in memory of Packers founder, player, and long-time head coach,
Curly Lambeau, who had died two months earlier.
</item 50>

<item 51>
Los Angeles Lakers
The Los Angeles Lakers are an American professional basketball team based in Los Angeles. The Lakers compete in the National Basketball Association (NBA), as a
member of the league's Western Conference in the Pacific Division. The Lakers play their home games at Staples Center, an arena shared with the NBA's Los
Angeles Clippers, the Los Angeles Sparks of the Women's National Basketball Association, and the Los Angeles Kings of the National Hockey League. The Lakers are
one of the most successful teams in the history of the NBA, and have won 16 NBA championships, the second-most behind the Boston Celtics.
</item 51>

<item 52>
2000–01 WPHL season
The 2000-01 Western Professional Hockey League season was the fifth and final season of the Western Professional Hockey League, a North American minor pro
league. 14 teams participated in the regular season, and the Bossier-Shreveport Mudbugs were the league champions.
</item 52>

<item 53>
De Herdgang
De Herdgang is a football training facility in Eindhoven, Netherlands. It serves as the training ground and youth academy of PSV Eindhoven and also accommodates
its amateur teams. As of the 2014/2015 season Jong PSV play their home games at this facility.
</item 53>

<item 54>
Utah Jazz
The Utah Jazz are an American professional basketball team based in Salt Lake City, Utah. The Jazz compete in the National Basketball Association (NBA) as a
member club of the league's Western Conference Northwest Division. Since 1991, the team has played its home games at Vivint Smart Home Arena. The franchise
began play in 1974 as the New Orleans Jazz (as a tribute to New Orleans' history of originating Jazz music), an expansion team based in New Orleans; the Jazz
moved to Salt Lake City in 1979.
</item 54>

<item 55>
Fox Sports West and Prime Ticket
Fox Sports West and Prime Ticket are American regional sports networks owned by The Walt Disney Company, and operate as Fox Sports Networks affiliates. The
channels broadcast regional coverage of professional and collegiate sports events in California, focusing primarily on professional sports teams based in the
Greater Los Angeles area. Fox Sports West and Prime Ticket maintain general offices and studios based at the Staples Center in Downtown Los Angeles.
</item 55>

<item 56>
Exhibition game
Several MLB teams used to play regular exhibition games during the year against nearby teams in the other major league, but regular-season interleague play has
made such games unnecessary. The two Canadian MLB teams, the Toronto Blue Jays of the American League and the Montreal Expos of the National League, met
annually to play the Pearson Cup exhibition game; this tradition ended when the Expos moved to Washington DC for the 2005 season. Similarly, the New York
Yankees played in the Mayor's Trophy Game against various local rivals from 1946 to 1983.
</item 56>

<item 57>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 57>

<item 58>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 58>

<item 59>
Chicago Cubs
In 1984, each league had two divisions, East and West. The divisional winners met in a best-of-5 series to advance to the World Series, in a "2–3" format, first
two games were played at the home of the team who did not have home field advantage. Then the last three games were played at the home of the team, with home
field advantage. Thus the first two games were played at Wrigley Field and the next three at the home of their opponents, San Diego. A common and unfounded myth
is that since Wrigley Field did not have lights at that time the National League decided to give the home field advantage to the winner of the NL West. In fact,
home field advantage had rotated between the winners of the East and West since 1969 when the league expanded. In even numbered years, the NL West had home
field advantage. In odd numbered years, the NL East had home field advantage. Since the NL East winners had had home field advantage in 1983, the NL West
winners were entitled to it.
</item 59>

<item 60>
Great American Ball Park
Statistic Player (s) / Team First game vs. Pittsburgh Pirates First hit Ken Griffey Jr. (a double) First home run Reggie Sanders, Pirates First Reds home run
Austin Kearns, later in the same game First ceremonial first pitch George H.W. Bush First at - bat Kenny Lofton (a ground out)
</item 60>

<item 61>
Vermont Lady Voltage
Vermont Lady Voltage was a professional American women’s soccer team, founded in 2005, which is a member of the United Soccer Leagues W-League. Voltage played
in the Northern Division of the Central Conference. They play their home games at the Collins-Perley Sports Complex in the city of St. Albans, Vermont, 27 miles
north of the state's largest city, Burlington. The team's colors are black and white, and gold and blue. The team was a sister organization of the men's Vermont
Voltage team, which plays in the USL Premier Development League.
</item 61>

<item 62>
Green Bay Packers
The Green Bay Packers is a professional American football team based in Green Bay, Wisconsin. The Packers compete in the National Football League (NFL) as a
member club of the league's National Football Conference (NFC) North division. It is the third - oldest franchise in the NFL, dating back to 1919, and is the
only non-profit, community - owned major league professional sports team based in the United States. Home games have been played at Lambeau Field since 1957.
</item 62>

<item 63>
Yankee Stadium
Yankee Stadium is a stadium located in the Concourse neighborhood of the Bronx in New York City. It serves as the home ballpark for the New York Yankees of
Major League Baseball (MLB), and is also the home park for New York City FC of Major League Soccer (MLS). The $2.3 billion stadium, built with $1.2 billion in
public subsidies, replaced the original Yankee Stadium in 2009. It is located one block north of the original, on the 24 - acre (9.7 ha) former site of Macombs
Dam Park; the 8 - acre (3.2 ha) site of the original stadium is now a public park called Heritage Field.
</item 63>

<item 64>
Oklahoma City
Oklahoma City is the annual host of the Big 12 Baseball Tournament, the World Cup of Softball, and the annual NCAA Women's College World Series. The city has
held the 2005 NCAA Men's Basketball First and Second round and hosted the Big 12 Men's and Women's Basketball Tournaments in 2007 and 2009. The major
universities in the area – University of Oklahoma, Oklahoma City University, and Oklahoma State University – often schedule major basketball games and other
sporting events at Chesapeake Energy Arena and Chickasaw Bricktown Ballpark, although most home games are played at their campus stadiums.
</item 64>

<item 65>
Hanover
Hannover 96 (nickname Die Roten or 'The Reds') is the top local football team that plays in the Bundesliga top division. Home games are played at the HDI-Arena,
which hosted matches in the 1974 and 2006 World Cups and the Euro 1988. Their reserve team Hannover 96 II plays in the fourth league. Their home games were
played in the traditional Eilenriedestadium till they moved to the HDI Arena due to DFL directives. Arminia Hannover is another very traditional soccer team in
Hanover that has played in the first league for years and plays now in the Niedersachsen-West Liga (Lower Saxony League West). Home matches are played in the
Rudolf-Kalweit-Stadium.
</item 65>

<item 66>
Fleur-de-lis
The fleur - de-lis is used by a number of sports teams, especially when it echoes a local flag. This is true with the former Quebec Nordiques National Hockey
League team and the former Montreal Expos Major League Baseball team, the Serie A team Fiorentina, the Bundesliga side SV Darmstadt 98 (also known as Die Lilien
-- The Lilies), the Major League Soccer team the Montreal Impact, the sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League, the
Rugby League team Wakefield Trinity Wildcats and the NPSL team Detroit City FC. Marc - André Fleury, a Canadian ice hockey goaltender, has a fleur - de-lis logo
on his mask. The UFC Welterweight Champion from 2006 to 2013, Georges St - Pierre, has a tattoo of the fleur - de-lis on his right calf. The IT University of
Copenhagen's soccer team ITU F.C. has it in their logo. France used the symbol in the official emblem on the 2019 FIFA Women's World Cup
</item 66>

<item 67>
Nanjing
As a major Chinese city, Nanjing is home to many professional sports teams. Jiangsu Sainty, the football club currently staying in Chinese Super League, is a
long-term tenant of Nanjing Olympic Sports Center. Jiangsu Nangang Basketball Club is a competitive team which has long been one of the major clubs fighting for
the title in China top level league, CBA. Jiangsu Volleyball men and women teams are also traditionally considered as at top level in China volleyball league.
</item 67>

<item 68>
PK Park
PK Park is named after former Oregon athletic director Pat Kilkenny, whose donations helped to fund the stadium. Designed by sport architect DLR Group, PK Park
has 3,000 fixed seats in the main seating bowl and a total capacity of 4,000 spectators. Fan amenities include a video board, landscaped areas for hospitality,
a tiered party plaza called "Fowl Territory", a picnic plaza, and eight upper level suites. It is located just east of Autzen Stadium; the baseball park was
built on the northeast section of the football stadium's parking lot.
</item 68>

<item 69>
Huntsville Rockets
The Huntsville Rockets were a professional American football team based in Huntsville, Alabama, from 1962 through 1966. They played their home games at
Goldsmith–Schiffman Field.
</item 69>

<item 70>
Canadian Football League
The Canadian Football League (CFL; French: Ligue canadienne de football, LCF) is a professional sports league in Canada. The CFL is the highest level of
competition in Canadian football. Its nine teams, which are located in nine separate cities, are divided into two divisions: the East Division, with four teams,
and the West Division with five teams.
</item 70>

<item 71>
History of the San Diego Chargers
The professional American football team the Los Angeles Chargers was founded in 1959 as a charter member of the American Football League. The team played the
1960 season in Los Angeles and moved to San Diego the following year, where they played from 1961 - 2016. The Chargers' returned to Los Angeles in 2017.
</item 71>

<item 72>
Colorado Rapids
The Colorado Rapids are an American professional soccer club based in the Denver suburb of Commerce City, Colorado. The Rapids compete in Major League Soccer
(MLS) as a member of the Western Conference. The franchise began play in 1996 as one of the charter clubs in MLS.
</item 72>

<item 73>
Globe Life Field
Globe Life Field is a baseball park under construction in Arlington, Texas. It will serve as the home of the Texas Rangers of Major League Baseball. Globe Life
and Accident Insurance Company, a subsidiary of McKinney, Texas - based Torchmark Corporation, owns the naming rights for the facility through 2048. The new
ballpark is going to be constructed across the street just south of Globe Life Park.
</item 73>

<item 74>
Major League Baseball draft
The first amateur draft was held in 1965. Unlike most sports drafts, the first - year player draft is held mid-season, in June. Another distinguishing feature
of this draft in comparison with those of other North American major professional sports leagues is its sheer size: under the current collective bargaining
agreement the draft lasts 40 rounds, plus compensatory picks. In contrast, the NFL draft lasts for seven rounds (a maximum of 256 selections), the NHL entry
draft lasts seven rounds and roughly 215 picks, and the NBA draft lasts for only two rounds (60 selections).
</item 74>

<item 75>
Little League Baseball
1971: The aluminum baseball bat is first used. It was partly developed by Little League Baseball. Lloyd McClendon of Gary, Indiana, dominates the Little League
World Series, hitting five home runs in five at - bats. He later played in the Major Leagues and become the first Little League graduate to manage an MLB club
with the Pittsburgh Pirates.
</item 75>

<item 76>
Kimbrough Memorial Stadium
Kimbrough Memorial Stadium is a stadium in Canyon, Texas. It is owned by Canyon Independent School District, and is primarily primarily used for American
football. It is the home stadium for Canyon High School and Randall High School of Canyon Independent School District, and is the former home of West Texas A&M
University. The stadium holds 20,000 people and was built in 1959. It was originally called Buffalo Bowl on Canyon Hill but was renamed Kimbrough Memorial
Stadium in 1971 in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
</item 76>

<item 77>
West Dallas Kings
West Dallas Kings were an American soccer team, founded in 2001 by Michael Gordon, Reagan Angell, and David Angell, who were members of the United Soccer
Leagues Premier Development League (PDL), the fourth tier of the American Soccer Pyramid, for only one season. Coached by Jim Benedek.
</item 77>

<item 78>
New York City
New York City is home to the headquarters of the National Football League, Major League Baseball, the National Basketball Association, the National Hockey
League, and Major League Soccer. The New York metropolitan area hosts the most sports teams in these five professional leagues. Participation in professional
sports in the city predates all professional leagues, and the city has been continuously hosting professional sports since the birth of the Brooklyn Dodgers in
1882. The city has played host to over forty major professional teams in the five sports and their respective competing leagues, both current and historic. Four
of the ten most expensive stadiums ever built worldwide (MetLife Stadium, the new Yankee Stadium, Madison Square Garden, and Citi Field) are located in the New
York metropolitan area. Madison Square Garden, its predecessor, as well as the original Yankee Stadium and Ebbets Field, are some of the most famous sporting
venues in the world, the latter two having been commemorated on U.S. postage stamps.
</item 78>

<item 79>
1998 Milwaukee Brewers season
The Milwaukee Brewers' 1998 season was the first season for the franchise as a member of the National League. The Brewers finished in fifth in the NL Central,
28 games behind the Houston Astros, with a record of 74 wins and 88 losses. Before the 1998 regular season began, two new teams -- the Arizona Diamondbacks and
Tampa Bay Devil Rays -- were added by Major League Baseball. This resulted in the American League and National League having fifteen teams. However, in order
for MLB officials to continue primarily intraleague play, both leagues would need to carry a number of teams that was divisible by two, so the decision was made
to move one club from the AL Central to the NL Central.
</item 79>

<item 80>
Major League Baseball
Major League Baseball (MLB) is a professional baseball organization, the oldest of the four major professional sports leagues in the United States and Canada. A
total of 30 teams play in the National League (NL) and American League (AL), with 15 teams in each league. The NL and AL operated as separate legal entities
from 1876 and 1901 respectively. After cooperating but remaining legally separate entities since 1903, the leagues merged into a single organization led by the
Commissioner of Baseball in 2000. The organization also oversees Minor League Baseball, which comprises about 240 teams affiliated with the Major League clubs.
With the World Baseball Softball Confederation, MLB manages the international World Baseball Classic tournament.
</item 80>

<item 81>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 81>

<item 82>
Tucson Amigos
The Tucson Amigos were a soccer club based in Tucson, Arizona that competed in the SISL, USISL and United Soccer Leagues. Founder of the Tucson Amigos was
Dennis Archer a local business owner of the Tucson Amigos Indoor Soccer Center.
</item 82>

<item 83>
Soccer in the United States
Soccer in the United States is governed by the United States Soccer Federation. The organization governs most levels of soccer in the country, including the
national teams, professional leagues, and the amateur game with the exception of colleges and high schools. As of May 2015, over 24.4 million people play soccer
in the United States. In 2017, Gallup reported that soccer was the third-most played team sport in the U.S., behind only basketball and American football. The
popularity of the sport in the U.S. has been growing since the 1960s and 1970s, and received a significant boost when the United States hosted the 1994 FIFA
World Cup and 1999 FIFA Women's World Cup. It is the fourth most popular sport in the United States behind American football, baseball and basketball, and is
the second fastest growing sport in America, surpassed only by lacrosse.
</item 83>

<item 84>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 84>

<item 85>
Buffalo Braves
The Buffalo Braves were an American professional basketball franchise based in Buffalo, New York. The Braves competed in the National Basketball Association
(NBA) as a member club of the league's Eastern Conference Atlantic Division from 1970 until 1978. In 1978, Braves owner John Y. Brown Jr. swapped franchises
with then - Boston Celtics owner Irv Levin, who then moved the team to San Diego, where it was renamed the San Diego Clippers. The franchise moved to Los
Angeles in 1984, and is now known as the Los Angeles Clippers.
</item 85>

<item 86>
Pittsburgh Condors
The Pittsburgh Condors were a professional basketball team in the original American Basketball Association. Originally called the Pittsburgh Pipers, they were a
charter franchise of the ABA and captured the first league title. The team played their home games in Pittsburgh's Civic Arena.
</item 86>

<item 87>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 87>

<item 88>
Bowling Green Ballpark
Bowling Green Ballpark was designed by architectural firm DLR Group. The outfield wall in Bowling Green Ballpark is unique in that it is concave in right-center
because of the shape of a pre-existing road behind the field. The large video board in right-center includes a 16-foot by 32-foot video screen. Embedded in the
left field wall is a 6-foot by 68-foot LED display board, behind which is a picnic area. There are two grass lawn seating areas- one in left-center and one at
the right field line. The kids play area boasts an inflatable customized with the Hot Rods' logo, a carousel, and a playground. The Reinhart Club is a bar
located on suite level directly behind home plate. Also on the suite level are 10 suites, the Hall of Fame suite, and a party deck, The Coca-Cola Deck.
</item 88>

<item 89>
Pohang Baseball Stadium
Pohang Baseball Stadium is a baseball stadium in Pohang, South Korea. The stadium is currently being used as a second home of the KBO League team Samsung Lions.
</item 89>

<item 90>
Los Angeles Lakers
The Los Angeles Lakers are an American professional basketball team based in Los Angeles. The Lakers compete in the National Basketball Association (NBA), as a
member of the league's Western Conference in the Pacific Division. The Lakers play their home games at Staples Center, an arena shared with the NBA's Los
Angeles Clippers, the Los Angeles Sparks of the Women's National Basketball Association, and the Los Angeles Kings of the National Hockey League. The Lakers are
one of the most successful teams in the history of the NBA, and have won 16 NBA championships (11 in Los Angeles), their most recent being in 2010.
</item 90>

<item 91>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 91>

<item 92>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 92>

<item 93>
New Haven, Connecticut
New Haven has a history of professional sports franchises dating back to the 19th century and has been the home to professional baseball, basketball, football,
hockey, and soccer teams—including the New York Giants of the National Football League from 1973 to 1974, who played at the Yale Bowl. Throughout the second
half of the 20th century, New Haven consistently had minor league hockey and baseball teams, which played at the New Haven Arena (built in 1926, demolished in
1972), New Haven Coliseum (1972–2002), and Yale Field (1928–present).
</item 93>

<item 94>
Unidad Deportiva Acapulco
Unidad Deportiva Acapulco ("English:Acapulco Sports Complex") is a sports complex composed of a 13,000-seat soccer and track and field stadium and a baseball
stadium which can seat thousands. The soccer/track stadium, which originally seated 8,600, is currently home to the Guerreros Acapulco soccer team of the
Mexican Segunda División Profesional, which began play in 2009. The baseball stadium is currently used for amateur and semi-pro baseball, and skateboarding.
</item 94>

<item 95>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 95>

<item 96>
Chicago Cubs
The Chicago Cubs are an American professional baseball team based in Chicago, Illinois. The Cubs compete in Major League Baseball (MLB) as a member club of the
National League (NL) Central division. The team plays its home games at Wrigley Field, located on the city's North Side. The Cubs are one of two major league
teams in Chicago; the other, the Chicago White Sox, is a member of the American League (AL) Central division. The Cubs, first known as the White Stockings, was
a founding member of the NL in 1876, becoming the Chicago Cubs in 1903.
</item 96>

<item 97>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 97>

<item 98>
Boston Red Sox
The Boston Red Sox are an American professional baseball team based in Boston, Massachusetts. The Red Sox compete in Major League Baseball (MLB) as a member
club of the American League (AL) East division. The Red Sox have won nine World Series championships, tied for the third-most of any MLB team, and they have
played in 13. Their most recent appearance and win was in . In addition, they won the American League pennant, but were not able to defend their 1903 World
Series championship when the New York Giants refused to participate in the 1904 World Series. Founded in as one of the American League's eight charter
franchises, the Red Sox' home ballpark has been Fenway Park since . The "Red Sox" name was chosen by the team owner, John I. Taylor, "circa" 1908, following the
lead of previous teams that had been known as the "Boston Red Stockings", including the forerunner of the Atlanta Braves.
</item 98>

<item 99>
Lehigh Valley IronPigs
The Lehigh Valley IronPigs are a professional Minor League Baseball team that plays in the International League. The IronPigs are the Triple-A affiliate of the
Philadelphia Phillies. The team plays their home games at Coca-Cola Park in Allentown, Pennsylvania. Coca-Cola Park, which opened for the start of the IronPigs'
first season in 2008, seats up to 8,100, with a capacity of 10,000, and cost $50.25 million to complete. In 2016, "Forbes" listed the IronPigs as the
fourth-most valuable Minor League Baseball team with a value of $43 million.
</item 99>

<item 100>
Milwaukee Badgers
The Milwaukee Badgers were a professional American football team, based in Milwaukee, Wisconsin, that played in the National Football League from 1922 to 1926.
The team played its home games at Athletic Park, later known as Borchert Field, on Milwaukee's north side. The team was notable for having a large number of
African-American players for the time.
</item 100>
=== END ITEM id=a9f877fb2e48ad5d ===

=== ITEM id=9d439783c67b927e ===
Gold sentences and facts:
Sentence 0: The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
  Fact 0.0: The Senate is currently composed of 51 Republicans.
  Fact 0.1: The Senate is currently composed of 47 Democrats.
  Fact 0.2: The Senate is currently composed of 2 independents.
  Fact 0.3: Both independents caucus with the Democrats.
Sentence 1: The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster, requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin their duties.
  Fact 1.0: The heads of the executive departments are nominated by the President.
  Fact 1.1: All other federal agency heads are nominated by the President.
  Fact 1.2: Nominees are presented to the Senate for confirmation or rejection by a simple majority.
  Fact 1.3: Before the use of the "nuclear option" during the 113th US Congress, nominees could have been blocked by filibuster.
  Fact 1.4: Before the use of the "nuclear option" during the 113th US Congress, cloture had to be invoked by a supermajority to further consideration.
  Fact 1.5: If approved, nominees receive their commission scroll, are sworn in, and then begin their duties.
Sentence 2: Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy. This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as well as the second consecutive midterm election where party control of the said chamber changed hands. Notable freshmen included future Senators Cory Gardner, Todd Young, James Lankford, and Tim Scott, future Governor of Delaware John Carney, future Director of the Office of Management and Budget Mick Mulvaney, future Secretary of State Mike Pompeo, future Lieutenant Governor of Arkansas Tim Griffin, and future Louisiana Attorney General Jeff Landry.
  Fact 2.0: Republicans regained control of the House that they had lost in the 2006 midterm elections.
  Fact 2.1: Republicans picked up a net total of 63 seats in the 2010 election.
  Fact 2.2: The 2010 election erased the gains Democrats made in 2006 and 2008.
  Fact 2.3: The sitting US President's party usually loses seats in a midterm election.
  Fact 2.4: The 2010 election resulted in the highest loss of a party in a House midterm election since 1938.
  Fact 2.5: The 2010 election produced the largest House swing since 1948.
  Fact 2.6: The 2010 election was the Republicans' largest gain in House seats since 1938.
  Fact 2.7: Republicans gained the most in New York state, where they picked up six seats.
  Fact 2.8: In New York, Republicans defeated five incumbents.
  Fact 2.9: In New York, Republicans won an open Democratic district.
  Fact 2.10: The heavy Democratic losses were attributed to anger with President Obama.
  Fact 2.11: The heavy Democratic losses were attributed to opposition to the Affordable Care Act.
  Fact 2.12: The heavy Democratic losses were attributed to large budget deficits and the weak economy.
  Fact 2.13: 2010 was the third consecutive midterm election in a president's first term where the Republican Party made gains in the House of Representatives.
  Fact 2.14: 2010 was the second consecutive midterm election where party control of the House changed hands.
  Fact 2.15: Cory Gardner, Todd Young, James Lankford, and Tim Scott were notable freshmen who were future Senators.
  Fact 2.16: John Carney was a notable freshman who was the future Governor of Delaware.
  Fact 2.17: Mick Mulvaney was a notable freshman who was the future Director of the Office of Management and Budget.
  Fact 2.18: Mike Pompeo was a notable freshman who was the future Secretary of State.
  Fact 2.19: Tim Griffin was a notable freshman who was the future Lieutenant Governor of Arkansas.
  Fact 2.20: Jeff Landry was a notable freshman who was the future Louisiana Attorney General.

Retrieved items:
<item 1>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 1>

<item 2>
Majority leader
In the United States House of Representatives, the majority leader is elected by U.S. Congressmen in the political party holding the largest number of seats in
the House. While the responsibilities vary depending upon the political climate, the Majority Leader of the United States House of Representatives typically
sets the floor agenda and oversees the committee chairmen.
</item 2>

<item 3>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 3>

<item 4>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 4>

<item 5>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 5>

<item 6>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 6>

<item 7>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 7>

<item 8>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 8>

<item 9>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 9>

<item 10>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 10>
=== END ITEM id=9d439783c67b927e ===
