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

=== ITEM id=c16ab42edd18ec64 ===
Gold sentences and facts:
Sentence 0: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 0.0: MVP voting takes place before the postseason.
  Fact 0.1: MVP results are not announced until after the World Series.
  Fact 0.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 0.3: The BBWAA reduced that number to two per league city in 1961.
  Fact 0.4: The BBWAA does not offer a clear-cut definition of what "most valuable" means.
  Fact 0.5: The BBWAA leaves the judgment of what "most valuable" means to the individual voters.
Sentence 1: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 1.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 1.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 1.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 1.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 1.4: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 1.5: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 18 World Series and won 6.
  Fact 1.6: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.
Sentence 2: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 2.0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx.
  Fact 2.1: The New York Yankees compete in Major League Baseball as a member club of the American League East division.
  Fact 2.2: The New York Yankees are one of two major league clubs based in New York City.
  Fact 2.3: The other major league club based in New York City is the National League's New York Mets.
  Fact 2.4: In the season, the club began play in the AL as the Baltimore Orioles.
  Fact 2.5: That original Baltimore Orioles club was not related to the modern Baltimore Orioles.
  Fact 2.6: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 2.7: Frank Farrell and Bill Devery moved the franchise to New York City and renamed the club the New York Highlanders.
  Fact 2.8: The Highlanders were officially renamed the Yankees.
Sentence 3: The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
  Fact 3.0: The 2018 Major League Baseball season began on March 29, 2018.
  Fact 3.1: The 2018 Major League Baseball season is scheduled to end on September 30.
  Fact 3.2: The 2018 Postseason will begin on October 2.
  Fact 3.3: The 2018 World Series is set to begin on October 23.
  Fact 3.4: A potential Game 7 of the 2018 World Series is scheduled on October 31.

Retrieved items:
<item 1>
MLB Tonight
MLB Tonight is the signature program that airs on MLB Network and is simulcast on MLB Network Radio. The show offers complete coverage of all Major League
Baseball games from 6pm ET till 1am ET during the regular season, and gives news from all 30 MLB teams during the offseason. It is taped live in Studio 3 of the
MLB Network facility in Secaucus, New Jersey, but also features segments taped in Studio 42. The program aired from the beginning of Spring Training to the end
of the World Series and was replaced in the offseason by "Hot Stove", until it started to air in the offseason, and "Hot Stove" became MLB Network's weekday
morning show. The show won the Sports Emmy Award for best Daily Outstanding Studio Show for 2010, 2011, 2012, 2014 and 2015.
</item 1>

<item 2>
2002 World Series
The 2002 World Series was the championship series of Major League Baseball (MLB)'s 2002 season. The 98th edition of the World Series, it was a best - of - seven
playoff between the American League (AL) champion Anaheim Angels and the National League (NL) champion San Francisco Giants; the Angels defeated the Giants,
four games to three, to win their first World Series championship. The series was played from October 19 -- 27, 2002, at Pacific Bell Park in San Francisco and
Edison International Field of Anaheim in Anaheim.
</item 2>

<item 3>
2,000-yard club
MVP OPOY HOF Retired Ref 1973 O.J. Simpson Buffalo Bills 14 332 2,003 12 6.0 143.1 7 Yes Yes 1985 Yes 1984 Eric Dickerson Los Angeles Rams 16 379 2,105 14 5.6
131.6 14 No No 1999 Yes 1997 Barry Sanders Detroit Lions 16 335 2,053 11 6.1 128.3 Yes Yes Yes 1998 Terrell Davis Denver Broncos 16 392 2,008 21 5.1 125.5 Yes
Yes 2017 Yes 5 2003 Jamal Lewis Baltimore Ravens 16 387 2,066 14 5.3 129.1 8 No Yes No Yes 6 2009 Chris Johnson Tennessee Titans 16 358 2,006 14 5.6 125.4 No
Yes N / E No 7 2012 Adrian Peterson Minnesota Vikings 16 348 2,097 12 6.0 131.1 Yes Yes N / E No
</item 3>

<item 4>
LeBron James
Basketball (2001 -- 2003) Stats at NBA.com Stats at Basketball-Reference.com Medals (hide) Men's basketball Representing the United States Olympic Games 2008
Beijing Team 2012 London Team 2004 Athens Team FIBA World Championship 2006 Japan FIBA Americas Championship 2007 Las Vegas
</item 4>

<item 5>
Kevin Durant
Virginia) Montrose Christian School (Rockville, Maryland) College Texas (2006 -- 2007) NBA draft 2007 / Round: 1 / Pick: 2nd overall Selected by the Seattle
SuperSonics Playing career 2007 -- present Career history 2007 -- 2016 Seattle SuperSonics / Oklahoma City Thunder 2016 -- present Golden State Warriors Career
highlights and awards NBA champion (2017) NBA Finals MVP (2017) NBA Most Valuable Player (2014) 9 × NBA All - Star (2010 -- 2018) NBA All - Star Game MVP (2012)
5 × All - NBA First Team (2010 -- 2014) 2 × All - NBA Second Team (2016, 2017) 4 × NBA scoring champion (2010 -- 2012, 2014) NBA Rookie of the Year (2008) NBA
Rookie Challenge MVP (2009) 50 -- 40 -- 90 club (2013) Consensus National College Player of the Year (2007) Consensus first - team All - American (2007) Big 12
Player of the Year (2007) No.
</item 5>

<item 6>
Kobe Bryant
Kobe Bean Bryant (born August 23, 1978) is an American retired professional basketball player and businessman. He played his entire 20 - year career with the
Los Angeles Lakers of the National Basketball Association (NBA). He entered the NBA directly from high school and won five NBA championships with the Lakers.
Bryant is an 18 - time All - Star, 15 - time member of the All - NBA Team, and 12 - time member of the All - Defensive team. He led the NBA in scoring during
two seasons, and ranks third on the league's all - time regular season scoring and fourth on the all - time postseason scoring list. He holds the NBA record for
the most seasons playing with one franchise for an entire career, and is widely regarded as one of the greatest basketball players of all time. Bryant is the
first guard in NBA history to play for at least 20 seasons.
</item 6>

<item 7>
Premier League
Premier League Founded 20 February 1992; 26 years ago (1992 - 02 - 20) Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number
of teams 20 Level on pyramid Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA
Champions League UEFA Europa League Current champions Manchester City (3rd title) (2017 -- 18) Most championships Manchester United (13 titles) Most appearances
Gareth Barry (653) Top goalscorer Alan Shearer (260 goals) TV partners Sky Sports and BT Sport (live matches) Sky Sports and BBC (highlights) Website
premierleague.com 2018 -- 19 Premier League
</item 7>

<item 8>
2017 NBA Finals
The 2017 NBA Finals was the championship series of the National Basketball Association (NBA)'s 2016 -- 17 season and conclusion of the season's playoffs. The
Western Conference champion Golden State Warriors defeated the defending NBA champion and Eastern Conference champion Cleveland Cavaliers 4 games to 1. This
Finals was the first time in NBA history the same two teams had met for a third consecutive year. The Cavaliers sought to repeat as champions after winning the
championship in 2016, while the Warriors won the first meeting in 2015. Golden State earned home court advantage with a 2016 -- 17 regular season record of 67
-- 15, while Cleveland finished the regular season with a 51 -- 31 record. The Warriors entered the 2017 Finals after becoming the first team in NBA playoff
history to start 12 -- 0, while the Cavaliers entered the 2017 Finals with a 12 -- 1 record during the first three rounds of the postseason. The Warriors' 15 --
0 start in the playoffs is the most consecutive postseason wins in NBA history and their 16 -- 1 record is the best winning percentage (. 941) in NBA Playoff
history.
</item 8>

<item 9>
Forbes' list of the most valuable sports teams
The world's most valuable sports teams, as ranked annually by the American magazine Forbes, include teams from association football, American football,
baseball, and basketball. National Football League franchise Dallas Cowboys, valued at $4.2 billion, was named the world's most valuable sports team of 2017,
becoming the first non-association football team to top Forbes' ranking since its inception in 2010. English club Manchester United (2010 -- 12) and Spanish
club Real Madrid (2013 -- 15) have previously each been named the most valuable team three times.
</item 9>

<item 10>
BBC Sports Personality of the Year Award
The BBC Sports Personality of the Year Award is the main award of the BBC Sports Personality of the Year ceremony, which takes place each December. The winner
is the sportsperson, judged by a public vote, to have achieved the most that year. The recipient must either be British or reside and play a significant amount
of their sport in the United Kingdom. The winner is selected by a public - vote from a pre-determined shortlist. The most recent award winner is athlete Sir Mo
Farah, who won in 2017.
</item 10>

<item 11>
List of National Basketball Association longest winning streaks
This is a list of the longest winning streaks in National Basketball Association (NBA) history. The list includes streaks that started at the end of one season
and carried over into the following season. There are two lists, streaks that consist entirely of regular - season games and streaks made up of playoff games
only. The Los Angeles Lakers hold the record for the longest winning streak in NBA history. They won 33 straight games in the 1971 -- 72 season, compiling a
season - best 69 -- 13 record and went on to win the NBA Finals. In the 2016 -- 17 season, the Golden State Warriors posted a season - best 67 -- 15 regular -
season record and began the 2017 playoffs with a 15 game win - streak, the most consecutive wins in NBA playoff history. They went on to win the NBA
Championship with a 16 -- 1 (. 941 winning percentage) record, the best playoff record in NBA history.
</item 11>

<item 12>
Opening Day
Opening Day is the day on which professional baseball leagues begin their regular season. For Major League Baseball and most of the minor leagues, this day
typically falls during the first week of April.
</item 12>

<item 13>
Premier League
Between the 1992–93 season and the 2012–13 season, Premier League clubs had won the UEFA Champions League four times (as well as supplying five of the
runners-up), behind Spain's La Liga with six wins, and Italy's Serie A with five wins, and ahead of, among others, Germany's Bundesliga with three wins (see
table here). The FIFA Club World Cup (or the FIFA Club World Championship, as it was originally called) has been won by Premier league clubs once (Manchester
United in 2008), and they have also been runners-up twice, behind Brazil's Brasileirão with four wins, and Spain's La Liga and Italy's Serie A with two wins
each (see table here).
</item 13>

<item 14>
Tom Brady
Over his career, Brady has won two league MVP awards, five Super Bowls, and four Super Bowl MVP Awards. A 12 - time Pro Bowler, Brady has also twice led the NFL
in passing yardage. As of November 2017, he currently owns the third - highest career passer rating (97.9) among quarterbacks with at least 1,500 career passing
attempts. He has thrown for more passing yards and touchdowns than any quarterback in NFL postseason history; he also has won more playoff games than any other
quarterback. As a result of his highly successful career, Brady is rated among the greatest quarterbacks of all time.
</item 14>

<item 15>
NBA Defensive Player of the Year Award
Since its inception, the award has been given to 21 different players. Dikembe Mutombo and Ben Wallace have each won the award a record four times. Dwight
Howard is the only player to ever win the award in three consecutive seasons. Sidney Moncrief, Mark Eaton, Dennis Rodman, Hakeem Olajuwon, Alonzo Mourning, and
Kawhi Leonard have each won it twice. The most recent award recipient is Draymond Green of the Golden State Warriors.
</item 15>

<item 16>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 16>

<item 17>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 17>

<item 18>
2018 NFL season
The 2018 NFL season is the 99th season of the National Football League (NFL). The season began on September 6, 2018 with the NFL Kickoff Game with the defending
Super Bowl LII champion Philadelphia Eagles defeating the Atlanta Falcons 18 -- 12. The season will conclude with Super Bowl LIII, the league's championship
game, on February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 18>

<item 19>
Houston Astros
The Astros clinched their first division title as a member of the American League West division, and first division title overall since 2001. They also became
the first team in Major League history to win three different divisions, the National League West in 1980 and 1986, the National League Central from 1997 --
1999 and 2001, and now the American League West in 2017. On September 29, the Astros won their 100th game of the season, the second time the Astros finished a
season with over 100 wins (the other time was in 1998). They finished 101 -- 61 (with a 21 - game lead in the division), and faced the Red Sox in the second
round of the AL playoffs. The Astros defeated the Red Sox three games to one, and advanced to the American League Championship Series against the New York
Yankees. The Astros won the ALCS four games to three, and advanced to the World Series to play against the Los Angeles Dodgers. The Astros defeated the Dodgers
in the deciding seventh game of the World Series, winning the first championship in franchise history.
</item 19>

<item 20>
2018–19 NHL season
The 2018 -- 19 NHL season will be the 102nd season of operation (101st season of play) of the National Hockey League. 31 teams will be competing in an 82 - game
regular season. The regular season is scheduled to begin on October 3, 2018, and will end on April 6, 2019. The 2019 Stanley Cup playoffs will then begin a few
days afterwards, with the Stanley Cup Finals held in early June.
</item 20>

<item 21>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 21>

<item 22>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 22>

<item 23>
Buster Posey
308 Hits 1,160 Home runs 128 Runs batted in 594 Teams San Francisco Giants (2009 -- present) Career highlights and awards 5 × All - Star (2012, 2013, 2015 --
2017) 3 × World Series champion (2010, 2012, 2014) NL MVP (2012) NL Rookie of the Year (2010) 3 × Silver Slugger Award (2012, 2014, 2015) Gold Glove Award
(2016) NL Hank Aaron Award (2012) NL Comeback Player of the Year (2012) NL batting champion (2012) Golden Spikes Award (2008) Dick Howser Trophy (2008) Medals
(hide) Men's baseball Representing United States World Baseball Classic 2017 Los Angeles Team
</item 23>

<item 24>
2017–18 NBA season
The 2017 -- 18 NBA season will be the 72nd season of the National Basketball Association (NBA). The regular season will begin on October 17, 2017, earlier than
previous seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosting a game
against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played
on February 18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14,
2018.
</item 24>

<item 25>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Los Angeles Lakers Position Small forward / Guard League NBA (1984 - 12 - 30) December 30, 1984 (age 33)
Akron, Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron,
Ohio) NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland
Cavaliers 2010 -- 2014 Miami Heat 2014 -- 2018 Cleveland Cavaliers 2018 -- present Los Angeles Lakers Career highlights and awards 3 × NBA champion (2012, 2013,
2016) 3 × NBA Finals MVP (2012, 2013, 2016) 4 × NBA Most Valuable Player (2009, 2010, 2012,
</item 25>

<item 26>
Exhibition game
However, from 1971 to 1975, NBA teams played preseason exhibitions against American Basketball Association teams. In the early days of the NBA, league clubs
sometimes challenged the legendary barnstorming Harlem Globetrotters, with mixed success. The NBA has played preseason games in Europe and Asia. In the 2006 and
2007 seasons, the NBA and the primary European club competition, the Euroleague, conducted a preseason tournament featuring two NBA teams and the finalists from
that year's Euroleague.[citation needed] In the 1998-99 and 2011-12 seasons, teams were limited to only two preseason games due to lockouts.
</item 26>

<item 27>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 27>

<item 28>
Astrodome
On Opening Day, April 9, 1965, a sold - out crowd of 47,879 watched an exhibition game between the Houston Astros and the New York Yankees. President Lyndon B.
Johnson and his wife Lady Bird were in attendance, as well as Texas Governor John Connally and Houston Mayor Louie Welch. Governor Connally tossed out the first
ball for the first game ever played indoors. Dick ``Turk ''Farrell of the Astros threw the first pitch. Mickey Mantle had both the first hit (a single) and the
first home run in the Astrodome. The Astros beat the Yankees that night, 2 - 1.
</item 28>

<item 29>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 29>

<item 30>
Hart Memorial Trophy
Wayne Gretzky won the award a record nine times during his career, eight consecutively. He has been named MVP more times than any other player in the history of
the other three North American major professional leagues (Major League Baseball (MLB), National Basketball Association, and National Football League). Barry
Bonds is second, having won the MVP award seven times in the MLB. Gretzky and his Edmonton Oilers teammate Mark Messier are the only players to win the Hart
Trophy with more than one team.
</item 30>

<item 31>
Jackie Robinson
Robinson had an exceptional 10 - year MLB career. He was the recipient of the inaugural MLB Rookie of the Year Award in 1947, was an All - Star for six
consecutive seasons from 1949 through 1954, and won the National League Most Valuable Player Award in 1949 -- the first black player so honored. Robinson played
in six World Series and contributed to the Dodgers' 1955 World Series championship.
</item 31>

<item 32>
Major League Baseball wild card
In Major League Baseball (MLB), the wild - card teams are the two teams in each of the two leagues (American and National) that have qualified for the
postseason despite failing to win their division. Both teams in each league possess the two best winning percentages in their respective league after the three
division winners. The wild card was first instituted in MLB in 1994, with one wild - card team per league advancing to the Division Series in the postseason to
face a division winner. In 2012, the system was modified to add a second wild - card team per league and pit each league's wild - card teams against each other
in a play - in game -- the MLB wild - card game -- the winner of which would then advance to the Division Series and play the team with the best record. This
system ensures that the team with the second - best record in each league, after the three division winners and the team with the first - best record in the
league that is a non-division winner, will also get a postseason berth, even if it is n't a division champion.
</item 32>

<item 33>
2017 NFL season
The 2017 regular season's 256 games will be played over a 17 - week schedule which began on September 7. Each of the league's 32 teams plays a 16 - game
schedule, with one bye week for each team. The slate also features games on Monday nights. There are games played on Thursday, including the National Football
League Kickoff game in prime time on September 7 and games on Thanksgiving Day. The regular season will conclude with a full slate of 16 games on Sunday,
December 31, all of which will be intra -- division matchups, as it has been since 2010.
</item 33>

<item 34>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 34>

<item 35>
Mike Trout
Mike Trout Trout in 2018 Los Angeles Angels -- No. 27 Center fielder Born: (1991 - 08 - 07) August 7, 1991 (age 27) Vineland, New Jersey Bats: Right Throws:
Right MLB debut July 8, 2011, for the Los Angeles Angels of Anaheim MLB statistics (through September 22, 2018) Batting average. 307 Hits 1,187 Home runs 240
Runs batted in 648 Stolen bases 189 Teams Los Angeles Angels of Anaheim / Los Angeles Angels (2011 -- present) Career highlights and awards 7 × All - Star (2012
-- 2018) 2 × AL MVP (2014, 2016) AL Rookie of the Year (2012) 5 × Silver Slugger Award (2012 -- 2016) AL Hank Aaron Award (2014) AL RBI leader (2014) AL stolen
base leader (2012) 30 -- 30 club (2012) Hit for the cycle on May 21, 2013
</item 35>

<item 36>
Chicago Cubs
In June, 1998 Sammy Sosa exploded into the pursuit of Roger Maris' home run record. Sosa had 13 home runs entering the month, representing less than half of
Mark McGwire's total. Sosa had his first of four multi-home run games that month on June 1, and went on to break Rudy York's record with 20 home runs in the
month, a record that still stands. By the end of his historic month, the outfielder's 33 home runs tied him with Ken Griffey, Jr. and left him only four behind
McGwire's 37. Sosa finished with 66 and won the NL MVP Award.
</item 36>

<item 37>
Miguel Cabrera
José Miguel Cabrera Torres (born April 18, 1983), commonly known as Miguel Cabrera and nicknamed "Miggy", is a Venezuelan professional baseball player. He is
the first baseman for the Detroit Tigers of Major League Baseball (MLB). Since his debut in 2003 he has been a two-time American League (AL) Most Valuable
Player (MVP) award winner, a four-time AL batting champion, and an 11-time MLB All-Star. He has played at first and third base for most of his major league
career, but primarily played left and right field before 2006. He claimed the 17th MLB Triple Crown in 2012, the first to do so in 45 seasons.
</item 37>

<item 38>
Tom Brady
Brady has been honored with four Super Bowl MVP awards (Super Bowl XXXVI, XXXVIII, XLIX, and LI), the most ever by a single player, has won two league MVP
awards (2007 and 2010), has been selected to 12 Pro Bowls, and has led his team to more division titles (14) than any other quarterback in NFL history. As of
the end of the 2016 season, Brady is fourth all - time in career passing yards, fourth in career touchdown passes, and third in career passer rating. His career
postseason record is 25 -- 9, winning more playoff games than any other quarterback, and he has appeared in more playoff games than any player at any position.
Brady has never had a losing season as a starting quarterback in the NFL. His combined regular - season and postseason wins are also the most of any quarterback
in NFL history. Because of his accomplishments and accolades, many analysts and sportswriters consider Brady to be among the greatest quarterbacks of all time.
Due to his late draft selection, Brady is considered to be the biggest ``steal ''in the history of the NFL Draft.
</item 38>

<item 39>
Major League Baseball draft
The first amateur draft was held in 1965. Unlike most sports drafts, the first - year player draft is held mid-season, in June. Another distinguishing feature
of this draft in comparison with those of other North American major professional sports leagues is its sheer size: under the current collective bargaining
agreement the draft lasts 40 rounds, plus compensatory picks. In contrast, the NFL draft lasts for seven rounds (a maximum of 256 selections), the NHL entry
draft lasts seven rounds and roughly 215 picks, and the NBA draft lasts for only two rounds (60 selections).
</item 39>

<item 40>
List of National Basketball Association annual scoring leaders
Wilt Chamberlain holds the all - time records for total points scored (4,029) and points per game (50.4) in a season; both records were achieved in the 1961 --
62 season. He also holds the rookie records for points per game when he averaged 37.6 points in the 1959 -- 60 season. Among active players, Kevin Durant has
the highest point total (2,593) and the highest scoring average (32.0) in a season; both were achieved in the 2013 -- 14 season.
</item 40>

<item 41>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 41>

<item 42>
Cleveland Cavaliers
LeBron James returned to the Cavs in 2014 -- 15 and led the team back to the playoffs for the first time since 2010, where they claimed their second Eastern
Conference championship. The following season, Cleveland again won the Eastern Conference and returned to the NBA Finals, where they won their first NBA
championship and first major sports title in the city since 1964. The 2016 NBA Finals victory over the Golden State Warriors marked the first time in Finals
history a team had come back to win the series after trailing three games to one. Through the 2016 -- 17 season, the Cavs have made 21 playoff appearances, and
won six Central Division titles, four Eastern Conference titles, and one NBA title.
</item 42>

<item 43>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 43>

<item 44>
Major League Baseball
Major League Baseball (MLB) is a professional baseball organization, the oldest of the four major professional sports leagues in the United States and Canada. A
total of 30 teams play in the National League (NL) and American League (AL), with 15 teams in each league. The NL and AL operated as separate legal entities
from 1876 and 1901 respectively. After cooperating but remaining legally separate entities since 1903, the leagues merged into a single organization led by the
Commissioner of Baseball in 2000. The organization also oversees Minor League Baseball, which comprises about 240 teams affiliated with the Major League clubs.
With the World Baseball Softball Confederation, MLB manages the international World Baseball Classic tournament.
</item 44>

<item 45>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. LeBron James holds the record for most All - Star Game selections among active players, with 14 selections. LeBron James also holds the
record for most consecutive games played, with 14. Bob Cousy and John Havlicek are tied for second most consecutive games actually played, appearing in 13
straight All - Star Games. Tim Duncan also played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named
to All - Star Game rosters, but never actually played in the game due to injury.
</item 45>

<item 46>
2017 Arena Football League season
The 2017 Arena Football League season is the 30th season in the history of the Arena Football League (AFL). Prior to the start of the season, the league
contracted to five teams. The 14 - game regular season began on April 7, 2017, when the two new teams, the Baltimore Brigade and the Washington Valor, faced off
in the Verizon Center, and ended on August 5, 2017, when the Tampa Bay Storm lost against the Philadelphia Soul.
</item 46>

<item 47>
MLB The Show 18
MLB The Show 18 is a baseball video game by SIE San Diego Studio and published by Sony Interactive Entertainment, based on Major League Baseball (MLB). It is
the thirteenth entry of the MLB: The Show franchise, and was released worldwide on March 27, 2018, for PlayStation 4. Aaron Judge is featured as the cover star
for the U.S. version, while Marcus Stroman is on the cover of the Canadian version. A limited amount of people were invited to a closed alpha, which began on
December 22, 2017, until December 26, 2017, to test the online servers. Those who pre-ordered the game received access to the game 4 days early, able to pick up
their copy of the game on March 23, 2018.
</item 47>

<item 48>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 48>

<item 49>
Super Bowl LV
Super Bowl LV, the 55th Super Bowl and the 51st modern - era National Football League (NFL) championship game, will decide the league champion for the 2020
season. The game is scheduled to be played on February 7, 2021 in Tampa, Florida (with the exact date pending potential changes to the NFL calendar). This will
be the fifth Super Bowl hosted by the Tampa area, with the last one being Super Bowl XLIII in 2009, and the third one held at Raymond James Stadium. The game
will be televised nationally by NBC. It will be the third time that the Super Bowl is in the same state in back to back years with Super Bowl LIV taking place
at Hard Rock Stadium in Miami Gardens, Florida.
</item 49>

<item 50>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosted a game against the
Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played on February
18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14, 2018.
</item 50>

<item 51>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set begin on September 6, 2018 with the NFL Kickoff Game,
likely to be hosted by the defending Super Bowl LII champion. The season will conclude with Super Bowl LIII, the league's championship game, on February 3, 2019
at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 51>

<item 52>
FC Barcelona
Barcelona won the treble in the 2014–2015 season, winning La Liga, Copa del Rey and UEFA Champions League titles, and became the first European team to have won
the treble twice. On 17 May, the club clinched their 23rd La Liga title after defeating Atlético Madrid. This was Barcelona's seventh La Liga title in the last
ten years. On 30 May, the club defeated Athletic Bilbao in the Copa del Rey final at Camp Nou. On 6 June, Barcelona won the UEFA Champions League final with a
3–1 win against Juventus, which completed the treble, the club's second in 6 years. Barcelona's attacking trio of Messi, Suárez and Neymar, dubbed MSN, scored
122 goals in all competitions, the most in a season for an attacking trio in Spanish football history.
</item 52>

<item 53>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 53>

<item 54>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 54>

<item 55>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 55>

<item 56>
2017 Major League Baseball All-Star Game
The 2017 Major League Baseball All - Star Game was the 88th edition of the Major League Baseball All Star Game. The game was hosted by the Miami Marlins and was
played at Marlins Park on July 11, 2017. It was televised nationally by Fox. The game was the first since 2002 whose outcome did not determine home - field
advantage for the World Series; instead, the team with the better regular - season record will have home - field advantage. The Marlins were announced as the
hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred; the game was the Marlins' first time hosting, leaving the Tampa Bay Rays as the
only MLB franchise not to have hosted an All - Star game.
</item 56>

<item 57>
2018 Major League Baseball season
The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World
Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
</item 57>

<item 58>
Jackie Robinson
In 1997, MLB retired his uniform number 42 across all major league teams; he was the first pro athlete in any sport to be so honored. MLB also adopted a new
annual tradition, ``Jackie Robinson Day '', for the first time on April 15, 2004, on which every player on every team wears No. 42.
</item 58>

<item 59>
Winning streak
The longest winning streak in Major League Baseball that does not include a tie is 22 games, achieved by the Cleveland Indians in 2017, which is also the
longest winning streak in the American League. The National League record for consecutive wins without a tie is 21 games, by the 1935 Chicago Cubs.
</item 59>

<item 60>
2016 UEFA Champions League Final
The 2016 UEFA Champions League Final was the final match of the 2015 -- 16 UEFA Champions League, the 61st season of Europe's premier club football tournament
organised by UEFA, and the 24th season since it was renamed from the European Champion Clubs' Cup to the UEFA Champions League. It was played at the San Siro
stadium in Milan, Italy, on 28 May 2016, between Spanish teams Real Madrid and Atlético Madrid, in a repeat of the 2014 final. It was the second time in the
tournament's history that both finalists were from the same city. Real Madrid won 5 -- 3 on a penalty shoot - out after a 1 -- 1 draw at the end of extra time,
securing a record - extending 11th title in the competition.
</item 60>

<item 61>
List of National Basketball Association annual scoring leaders
At 21 years and 197 days, Durant is the youngest scoring leader in NBA history, averaging 30.1 points in the 2009 -- 10 season. Russell Westbrook led the league
with an average of 31.6 points in the 2016 -- 17 season, when he also became the second NBA player to average a triple - double in a season. The most recent
champion is James Harden.
</item 61>

<item 62>
2012–13 Premier League
The 2012–13 Premier League (known as the Barclays Premier League for sponsorship reasons) was the 21st season of the Premier League, the English professional
league for association football clubs, since its establishment in 1992. The fixture schedule was released on 18 June 2012. The season began on 18 August 2012
and ended on 19 May 2013.
</item 62>

<item 63>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set to begin on September 6, 2018 with the NFL Kickoff Game, to
be hosted by the defending Super Bowl LII champion Philadelphia Eagles. The season will conclude with Super Bowl LIII, the league's championship game, on
February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 63>

<item 64>
Barry Bonds
298 Home runs 762 Hits 2,935 Runs batted in 1,996 Stolen bases 514 Teams Pittsburgh Pirates (1986 -- 1992) San Francisco Giants (1993 -- 2007) Career highlights
and awards 14 × All - Star (1990, 1992 -- 1998, 2000 -- 2004, 2007) 7 × NL MVP (1990, 1992, 1993, 2001 -- 2004) 8 × Gold Glove Award (1990 -- 1994, 1996 --
1998) 12 × Silver Slugger Award (1990 -- 1994, 1996, 1997, 2000 -- 2004) 3 × NL Hank Aaron Award (2001, 2002, 2004) 2 × NL batting champion (2002, 2004) 2 × NL
home run leader (1993, 2001) NL RBI leader (1993) MLB records 762 career home runs 73 home runs in a season 2,558 career walks 688 career intentional walks
</item 64>

<item 65>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 65>

<item 66>
List of La Liga top scorers
La Liga's all - time top goalscorer is Lionel Messi, who also holds the record for most goals scored in a season with 50 goals in 2011 - 12. Athletic Bilbao's
Telmo Zarra, who was the competition's all - time top scorer until 2014, was top scorer in six seasons between 1945 and 1953. Four other players -- Lionel
Messi, Real Madrid's Alfredo Di Stéfano, Quini of Sporting de Gijón and Barcelona, and Hugo Sánchez of Atlético Madrid and Real Madrid -- each finished as top
scorer in five seasons.
</item 66>

<item 67>
50 home run club
In Major League Baseball (MLB), the 50 home run club is the group of batters who have hit 50 or more home runs in a single season. Babe Ruth was the first to
achieve this, doing so in 1920. By reaching the milestone, he also became the first player to hit 30 and then 40 home runs in a single - season, breaking his
own record of 29 from the 1919 season. Ruth subsequently became the first player to reach the 50 home run club on four occasions, repeating the achievement in
1921, 1927 and 1928. He remained the only player to accomplish this until Mark McGwire and Sammy Sosa matched his feat in 1999 and 2001, respectively, thus
becoming the only players to achieve four consecutive 50 home run seasons. Barry Bonds hit the most home runs to join the club, collecting 73 in 2001. The most
recent player to reach the milestone is Giancarlo Stanton.
</item 67>

<item 68>
2016 Major League Baseball All-Star Game
The 2016 Major League Baseball All - Star Game was the 87th edition of the Major League Baseball All - Star Game. The game was hosted by the San Diego Padres
and was played at Petco Park on July 12, 2016. It was televised nationally on Fox. The American League All - Stars defeated the National League All - Stars by a
score of 4 -- 2 to win home field advantage for the 2016 World Series (which went to the Cleveland Indians). This was also the last time home - field advantage
for the World Series was determined by the outcome of the All - Star Game.
</item 68>

<item 69>
Ottawa Champions
The Ottawa Champions Baseball Club (French: Les Champions d'Ottawa) is a professional baseball team based in Ottawa, Ontario, Canada. The Champions made their
debut as a member of the Canadian American Association of Professional Baseball (Can - Am League) in 2015. They won their first league championship in 2016
defeating the Rockland Boulders 3 - 2 after being down 2 - 0 in the series, winning game 5, 3 - 1 with a complete game win by Austin Chrismon. They play their
home games at Raymond Chabot Grant Thornton Park. The Champions mascot is Champ.
</item 69>

<item 70>
LeBron James
LeBron Raymone James Sr. (/ ləˈbrɒn /; born December 30, 1984) is an American professional basketball player for the Los Angeles Lakers of the National
Basketball Association (NBA). Often considered the best basketball player in the world and regarded by some as the greatest player of all time, James' NBA
accomplishments are extensive and include four NBA Most Valuable Player Awards, three NBA Finals MVP Awards, two Olympic gold medals, three All - Star Game MVP
awards, and an NBA scoring title. He is the all - time NBA playoffs scoring leader and has amassed fourteen NBA All - Star Game appearances, twelve All - NBA
First Team designations, and five All - Defensive First Team honors.
</item 70>

<item 71>
The Franchise (TV series)
The Franchise is an American reality-documentary television show that debuted on July 13, 2011, on the Showtime television network. The series follows Major
League Baseball (MLB) teams before and during the baseball season.
</item 71>

<item 72>
Super Bowl
Super Bowl The generic Super Bowl logo used since Super Bowl XLV in 2011, showcasing the Vince Lombardi Trophy. First played January 15, 1967; 51 years ago
(1967 - 01 - 15) Trophy Vince Lombardi Trophy Recent and upcoming games 2017 season Super Bowl LII U.S. Bank Stadium (February 4, 2018) 2018 season Super Bowl
LIII Mercedes - Benz Stadium (February 3, 2019)
</item 72>

<item 73>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set to begin on September 6, 2018 with the NFL Kickoff Game
with the defending Super Bowl LII champion Philadelphia Eagles hosting the Atlanta Falcons. The season will conclude with Super Bowl LIII, the league's
championship game, on February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 73>

<item 74>
Season structure of the NHL
The season structure of the National Hockey League (NHL) is divided into the regular season and the Stanley Cup playoffs. In the regular season, which generally
runs from early October through early April, teams play 82 games which determine their standings. The three highest - placed teams in each division and two wild
card teams per conference enter the playoff elimination tournament to determine the Stanley Cup champion.
</item 74>

<item 75>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 75>

<item 76>
Eligibility for the NBA draft
The current eligibility rules were established under the NBA's 2005 collective bargaining agreement (CBA), which expired in 2011, resulting in a lockout. The
new CBA, approved in December 2011, made no changes to the draft rules, but called for the NBA and its players union to form a committee to discuss draft -
related issues. The basic rules that started in the 2006 draft are:
</item 76>

<item 77>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series, it was played between
October 24 and November 1. The series was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL)
champion Houston Astros. It was sponsored by the Internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 77>

<item 78>
List of highest-scoring NBA games
The highest - scoring regular season game is the triple - overtime game between the Detroit Pistons and the Denver Nuggets on December 13, 1983. The two teams
combined to score 370 points, with the Pistons defeating the Nuggets 186 -- 184. An NBA - record four players scored over 40 points in the game, including the
Nuggets' Kiki Vandeweghe with a game - high 51. The two teams also set several other NBA records, including the most points scored by one team (186 points), the
most points scored by a losing team (184), the most field goals by two teams (142), most field goals by one team (74) and most assists by two teams (93).
</item 78>

<item 79>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 79>

<item 80>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. Dirk Nowitzki and LeBron James both hold the record for most All - Star Game selections among active players, with 13 selections. Bob
Cousy, John Havlicek, and LeBron James are tied for the most consecutive games actually played, appearing in 13 straight All - Star Games. Tim Duncan also
played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named to All - Star Game rosters, but never
actually played in the game due to injury.
</item 80>

<item 81>
Kobe Bryant
Bryant was voted the league MVP in 2008 and led his team to the 2008 NBA Finals as the first seed in the Western Conference. In the 2008 Summer Olympics, he won
a gold medal as a member of the U.S. men's basketball team, occasionally referred to as ``The Redeem Team ''. He won another gold medal at the 2012 Summer
Olympics. He led the Lakers to two more championships in 2009 and 2010, winning the Finals MVP award on both occasions.
</item 81>

<item 82>
Atlanta Braves
From 1991 to 2005, the Braves were one of the most successful teams in baseball, winning division titles an unprecedented 14 consecutive times (omitting the
strike - shortened 1994 season in which there were no official division champions), and producing the greatest pitching rotation in the history of baseball. The
Braves won the NL West 1991 -- 93 and the NL East 1995 -- 2005, and they returned to the playoffs as the National League Wild Card in 2010. The Braves advanced
to the World Series five times in the 1990s, winning the title in 1995. Since their debut in the National League in 1876, the franchise has won 17 divisional
titles, 17 National League pennants, and three World Series championships -- in 1914 as the Boston Braves, in 1957 as the Milwaukee Braves, and in 1995 in
Atlanta. The Braves are the only Major League Baseball franchise to have won the World Series in three different home cities.
</item 82>

<item 83>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 83>

<item 84>
UEFA Men's Player of the Year Award
Year Player Club UEFA Best Player in Europe Award 2010 -- 11 Lionel Messi Barcelona 2011 -- 12 Andrés Iniesta Barcelona 2012 -- 13 Franck Ribéry Bayern Munich
2013 -- 14 Cristiano Ronaldo Real Madrid 2014 -- 15 Lionel Messi Barcelona 2015 -- 16 Cristiano Ronaldo Real Madrid UEFA Men's Player of the Year Award 2016 --
17 Cristiano Ronaldo Real Madrid
</item 84>

<item 85>
Kevin Durant
35 retired by the University of Texas FIBA World Championship MVP (2010) 2 × USA Basketball Male Athlete of the Year (2010, 2016) McDonald's All - American Game
MVP (2007) Stats at NBA.com Stats at Basketball-Reference.com Medals (hide) Men's basketball Representing United States Olympic Games 2012 London Team 2016 Rio
de Janeiro Team World Championship 2010 Turkey Team
</item 85>

<item 86>
Major League Baseball schedule
The Major League Baseball (MLB) season schedule consists of 162 games for each of the 30 teams in the American League (AL) and National League (NL), played over
approximately six months -- a total of 2,430 games, plus the postseason. The regular season runs from late March / early April to late September / early
October, followed by the postseason which can run to early November. The season begins with the official Opening Day, and, as of 2018, runs 261⁄2 weeks through
the last Sunday of September or first Sunday of October. One or more International Opener games may be scheduled outside the United States before the official
Opening Day. It is possible for a given team to play a maximum of 20 games in the postseason in a given year, provided the team is a wild card and advances to
each of the Division Series, Championship Series, and World Series with each series going the distance (5 games in the Division Series, 7 games in the League
Championship Series / World Series).
</item 86>

<item 87>
1992 BMW Open
The 1992 BMW Open was an Association of Tennis Professionals men's tennis tournament held in Munich, Germany. It was the 76th edition of the edition of the
tournament and was held from 27 April through 4 May 1992. Magnus Larsson won the singles title.
</item 87>

<item 88>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Cleveland Cavaliers Position Small forward League NBA (1984 - 12 - 30) December 30, 1984 (age 33) Akron,
Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron, Ohio)
NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland Cavaliers
2010 -- 2014 Miami Heat 2014 -- present Cleveland Cavaliers Career highlights and awards 3 × NBA champion (2012, 2013, 2016) 3 × NBA Finals MVP (2012, 2013,
2016) 4 × NBA Most Valuable Player (2009, 2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008,
</item 88>

<item 89>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 89>

<item 90>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series was played between October
24 and November 1. It was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL) champion
Houston Astros. It was sponsored by the internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 90>

<item 91>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 91>

<item 92>
Willie Mays
Mays won two National League (NL) Most Valuable Player (MVP) awards, ended his career with 660 home runs - third at the time of his retirement and currently
fifth all - time - and won a record - tying 12 Gold Glove awards beginning in 1957, when the award was introduced.
</item 92>

<item 93>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 25 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (15 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 93>

<item 94>
Exhibition game
It also used to be commonplace to have a team play an exhibition against Minor League affiliates during the regular season, but worries of injuries to players,
along with travel issues, have made this very rare. Exhibitions between inter-city teams in different leagues, like Chicago's Crosstown Classic and New York's
Subway Series which used to be played solely as exhibitions for bragging rights are now blended into interleague play. The annual MLB All-Star Game, played in
July between players from AL teams and players from NL teams, was long considered an exhibition match, but as of 2003 this status was questioned because the
league whose team wins the All-Star game has been awarded home field advantage for the upcoming World Series.
</item 94>

<item 95>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Top seed Houston Rockets Top scorer James Harden (Houston) Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 95>

<item 96>
Opening Day
Major League Baseball had most of its teams open the 2011 season on a Thursday (March 31) or Friday (April 1) rather than the traditional Monday, in order to
prevent the World Series from extending into November. Similarly, most teams opened the 2012 season on Thursday (April 5) or Friday (April 6). However,
subsequent seasons through 2017 returned to Monday openers for most teams. For the 2018 season, all 30 teams were scheduled to open the season on Thursday,
March 29 (the earliest domestic start for a regular season in MLB history, and the first time since 1968 that all major league teams were scheduled to start the
season on the same day, although two games were subsequently rained out and postponed to Friday, March 30).
</item 96>

<item 97>
Kobe Bryant
5 × NBA champion (2000 -- 2002, 2009, 2010) 2 × NBA Finals MVP (2009, 2010) NBA Most Valuable Player (2008) 18 × NBA All - Star (1998, 2000 -- 2016) 4 × NBA All
- Star Game MVP (2002, 2007, 2009, 2011) 11 × All - NBA First Team (2002 -- 2004, 2006 -- 2013) 2 × All - NBA Second Team (2000, 2001) 2 × All - NBA Third Team
(1999, 2005) 9 × NBA All - Defensive First Team (2000, 2003, 2004, 2006 -- 2011) 3 × NBA All - Defensive Second Team (2001, 2002, 2012) 2 × NBA scoring champion
(2006, 2007) NBA Slam Dunk Contest champion (1997) NBA All - Rookie Second Team (1997) Naismith Prep Player of the Year (1996)
</item 97>

<item 98>
New York Yankees
During the off - season, the Yankees retooled their roster with several star free agent acquisitions, including CC Sabathia, Mark Teixeira, and A.J. Burnett. At
the beginning of the 2009 season, the Yankees opened the new Yankee Stadium, located just a block north on River Avenue from their former home. The Yankees set
a major league record by playing error - free ball for 18 consecutive games from May 14 to June 1, 2009. The Yankees finished first in the AL East. In the ALDS
they defeated the Twins in a sweep before moving on to the ALCS where the Yankees defeated Angels in six games. They defeated the defending champions, the
Philadelphia Phillies, in Game 6 of the World Series 7 -- 3, to take the series 4 -- 2, their 27th World Series title.
</item 98>

<item 99>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 99>
=== END ITEM id=c16ab42edd18ec64 ===
