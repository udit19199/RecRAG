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

=== ITEM id=00bbfafba4ab0775 ===
Gold sentences and facts:
Sentence 0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 0.0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx.
  Fact 0.1: The New York Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 0.2: The New York Yankees are one of two major league clubs based in New York City.
  Fact 0.3: The other New York City major league club is the National League (NL)'s New York Mets.
  Fact 0.4: The club began play in the AL as the Baltimore Orioles, in a season.
  Fact 0.5: The Baltimore Orioles of that era had no relation to the modern Baltimore Orioles.
  Fact 0.6: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 0.7: Frank Farrell and Bill Devery moved the franchise to New York City.
  Fact 0.8: Frank Farrell and Bill Devery renamed the club the New York Highlanders.
  Fact 0.9: The Highlanders were officially renamed the Yankees in a year not stated in the sentence.
Sentence 1: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 1.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 1.1: The Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 1.2: The Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 1.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 1.4: The New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 1.5: The Brooklyn / Los Angeles Dodgers have appeared in 19 World Series and won 6.
  Fact 1.6: The Cincinnati Reds have appeared in 9 World Series and won 5.
Sentence 2: The 2017 Major League Baseball All - Star Game was the 88th edition of the Major League Baseball All Star Game. The game was hosted by the Miami Marlins and was played at Marlins Park on July 11, 2017. It was televised nationally by Fox. The game was the first since 2002 whose outcome did not determine home - field advantage for the World Series; instead, the team with the better regular - season record will have home - field advantage. The Marlins were announced as the hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred; the game was the Marlins' first time hosting, leaving the Tampa Bay Rays as the only MLB franchise not to have hosted an All - Star game.
  Fact 2.0: The 2017 Major League Baseball All-Star Game was the 88th edition of the Major League Baseball All-Star Game.
  Fact 2.1: The 2017 Major League Baseball All-Star Game was hosted by the Miami Marlins.
  Fact 2.2: The 2017 Major League Baseball All-Star Game was played at Marlins Park on July 11, 2017.
  Fact 2.3: The 2017 Major League Baseball All-Star Game was televised nationally by Fox.
  Fact 2.4: The 2017 Major League Baseball All-Star Game was the first since 2002 whose outcome did not determine home-field advantage for the World Series.
  Fact 2.5: Instead, the team with the better regular-season record will have home-field advantage in the World Series.
  Fact 2.6: The Marlins were announced as the hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred.
  Fact 2.7: The 2017 All-Star Game was the Marlins' first time hosting.
  Fact 2.8: Before the 2017 All-Star Game, the Tampa Bay Rays were the only MLB franchise not to have hosted an All-Star game.
Sentence 3: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 3.0: MVP voting takes place before the postseason.
  Fact 3.1: MVP results are not announced until after the World Series.
  Fact 3.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 3.3: The BBWAA reduced the number of writers polled to two per league city in 1961.
  Fact 3.4: The BBWAA does not offer a clear-cut definition of what "most valuable" means.
  Fact 3.5: The BBWAA leaves the judgment of what "most valuable" means to the individual voters.

Retrieved items:
<item 1>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 1>

<item 2>
2017 American League Championship Series
The Yankees upset the heavily - favored Cleveland Indians 3 -- 2 in the ALDS to advance. This is the Yankees' 16th appearance in the ALCS, and their second as a
Wild Card. Their last ALCS appearance came in the 2012 American League Championship Series where they got swept by the Detroit Tigers. They had won in eleven of
their previous fifteen appearances. This is the sixth straight year in which an AL East team has made it to the ALCS.
</item 2>

<item 3>
Chicago Cubs
In June, 1998 Sammy Sosa exploded into the pursuit of Roger Maris' home run record. Sosa had 13 home runs entering the month, representing less than half of
Mark McGwire's total. Sosa had his first of four multi-home run games that month on June 1, and went on to break Rudy York's record with 20 home runs in the
month, a record that still stands. By the end of his historic month, the outfielder's 33 home runs tied him with Ken Griffey, Jr. and left him only four behind
McGwire's 37. Sosa finished with 66 and won the NL MVP Award.
</item 3>

<item 4>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 4>

<item 5>
2016 Major League Baseball All-Star Game
The 2016 Major League Baseball All - Star Game was the 87th edition of the Major League Baseball All - Star Game. The game was hosted by the San Diego Padres
and was played at Petco Park on July 12, 2016. It was televised nationally on Fox. The American League All - Stars defeated the National League All - Stars by a
score of 4 -- 2 to win home field advantage for the 2016 World Series (which went to the Cleveland Indians). This was also the last time home - field advantage
for the World Series was determined by the outcome of the All - Star Game.
</item 5>

<item 6>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series was played between October
24 and November 1. It was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL) champion
Houston Astros. It was sponsored by the internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 6>

<item 7>
Miguel Cabrera
José Miguel Cabrera Torres (born April 18, 1983), commonly known as Miguel Cabrera and nicknamed "Miggy", is a Venezuelan professional baseball player. He is
the first baseman for the Detroit Tigers of Major League Baseball (MLB). Since his debut in 2003 he has been a two-time American League (AL) Most Valuable
Player (MVP) award winner, a four-time AL batting champion, and an 11-time MLB All-Star. He has played at first and third base for most of his major league
career, but primarily played left and right field before 2006. He claimed the 17th MLB Triple Crown in 2012, the first to do so in 45 seasons.
</item 7>

<item 8>
Kevin Durant
Virginia) Montrose Christian School (Rockville, Maryland) College Texas (2006 -- 2007) NBA draft 2007 / Round: 1 / Pick: 2nd overall Selected by the Seattle
SuperSonics Playing career 2007 -- present Career history 2007 -- 2016 Seattle SuperSonics / Oklahoma City Thunder 2016 -- present Golden State Warriors Career
highlights and awards NBA champion (2017) NBA Finals MVP (2017) NBA Most Valuable Player (2014) 9 × NBA All - Star (2010 -- 2018) NBA All - Star Game MVP (2012)
5 × All - NBA First Team (2010 -- 2014) 2 × All - NBA Second Team (2016, 2017) 4 × NBA scoring champion (2010 -- 2012, 2014) NBA Rookie of the Year (2008) NBA
Rookie Challenge MVP (2009) 50 -- 40 -- 90 club (2013) Consensus National College Player of the Year (2007) Consensus first - team All - American (2007) Big 12
Player of the Year (2007) No.
</item 8>

<item 9>
Jackie Robinson
Robinson had an exceptional 10 - year MLB career. He was the recipient of the inaugural MLB Rookie of the Year Award in 1947, was an All - Star for six
consecutive seasons from 1949 through 1954, and won the National League Most Valuable Player Award in 1949 -- the first black player so honored. Robinson played
in six World Series and contributed to the Dodgers' 1955 World Series championship.
</item 9>

<item 10>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. Dirk Nowitzki and LeBron James both hold the record for most All - Star Game selections among active players, with 13 selections. Bob
Cousy, John Havlicek, and LeBron James are tied for the most consecutive games actually played, appearing in 13 straight All - Star Games. Tim Duncan also
played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named to All - Star Game rosters, but never
actually played in the game due to injury.
</item 10>

<item 11>
LeBron James
Basketball (2001 -- 2003) Stats at NBA.com Stats at Basketball-Reference.com Medals (hide) Men's basketball Representing the United States Olympic Games 2008
Beijing Team 2012 London Team 2004 Athens Team FIBA World Championship 2006 Japan FIBA Americas Championship 2007 Las Vegas
</item 11>

<item 12>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 12>

<item 13>
Houston Astros
The Astros clinched their first division title as a member of the American League West division, and first division title overall since 2001. They also became
the first team in Major League history to win three different divisions, the National League West in 1980 and 1986, the National League Central from 1997 --
1999 and 2001, and now the American League West in 2017. On September 29, the Astros won their 100th game of the season, the second time the Astros finished a
season with over 100 wins (the other time was in 1998). They finished 101 -- 61 (with a 21 - game lead in the division), and faced the Red Sox in the second
round of the AL playoffs. The Astros defeated the Red Sox three games to one, and advanced to the American League Championship Series against the New York
Yankees. The Astros won the ALCS four games to three, and advanced to the World Series to play against the Los Angeles Dodgers. The Astros defeated the Dodgers
in the deciding seventh game of the World Series, winning the first championship in franchise history.
</item 13>

<item 14>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. LeBron James holds the record for most All - Star Game selections among active players, with 14 selections. LeBron James also holds the
record for most consecutive games played, with 14. Bob Cousy and John Havlicek are tied for second most consecutive games actually played, appearing in 13
straight All - Star Games. Tim Duncan also played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named
to All - Star Game rosters, but never actually played in the game due to injury.
</item 14>

<item 15>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 15>

<item 16>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 16>

<item 17>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 17>

<item 18>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 18>

<item 19>
Kobe Bryant
Bryant was voted the league MVP in 2008 and led his team to the 2008 NBA Finals as the first seed in the Western Conference. In the 2008 Summer Olympics, he won
a gold medal as a member of the U.S. men's basketball team, occasionally referred to as ``The Redeem Team ''. He won another gold medal at the 2012 Summer
Olympics. He led the Lakers to two more championships in 2009 and 2010, winning the Finals MVP award on both occasions.
</item 19>

<item 20>
Major League Baseball schedule
The Major League Baseball (MLB) season schedule consists of 162 games for each of the 30 teams in the American League (AL) and National League (NL), played over
approximately six months -- a total of 2,430 games, plus the postseason. The regular season runs from late March / early April to late September / early
October, followed by the postseason which can run to early November. The season begins with the official Opening Day, and, as of 2018, runs 261⁄2 weeks through
the last Sunday of September or first Sunday of October. One or more International Opener games may be scheduled outside the United States before the official
Opening Day. It is possible for a given team to play a maximum of 20 games in the postseason in a given year, provided the team is a wild card and advances to
each of the Division Series, Championship Series, and World Series with each series going the distance (5 games in the Division Series, 7 games in the League
Championship Series / World Series).
</item 20>

<item 21>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 21>

<item 22>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosted a game against the
Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played on February
18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14, 2018.
</item 22>

<item 23>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series, it was played between
October 24 and November 1. The series was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL)
champion Houston Astros. It was sponsored by the Internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 23>

<item 24>
Hart Memorial Trophy
Wayne Gretzky won the award a record nine times during his career, eight consecutively. He has been named MVP more times than any other player in the history of
the other three North American major professional leagues (Major League Baseball (MLB), National Basketball Association, and National Football League). Barry
Bonds is second, having won the MVP award seven times in the MLB. Gretzky and his Edmonton Oilers teammate Mark Messier are the only players to win the Hart
Trophy with more than one team.
</item 24>

<item 25>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 25>

<item 26>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 26>

<item 27>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 27>

<item 28>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Top seed Houston Rockets Top scorer James Harden (Houston) Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 28>

<item 29>
NBA Defensive Player of the Year Award
Since its inception, the award has been given to 21 different players. Dikembe Mutombo and Ben Wallace have each won the award a record four times. Dwight
Howard is the only player to ever win the award in three consecutive seasons. Sidney Moncrief, Mark Eaton, Dennis Rodman, Hakeem Olajuwon, Alonzo Mourning, and
Kawhi Leonard have each won it twice. The most recent award recipient is Draymond Green of the Golden State Warriors.
</item 29>

<item 30>
Cleveland Cavaliers
LeBron James returned to the Cavs in 2014 -- 15 and led the team back to the playoffs for the first time since 2010, where they claimed their second Eastern
Conference championship. The following season, Cleveland again won the Eastern Conference and returned to the NBA Finals, where they won their first NBA
championship and first major sports title in the city since 1964. The 2016 NBA Finals victory over the Golden State Warriors marked the first time in Finals
history a team had come back to win the series after trailing three games to one. Through the 2016 -- 17 season, the Cavs have made 21 playoff appearances, and
won six Central Division titles, four Eastern Conference titles, and one NBA title.
</item 30>

<item 31>
Major League Baseball wild card
In Major League Baseball (MLB), the wild - card teams are the two teams in each of the two leagues (American and National) that have qualified for the
postseason despite failing to win their division. Both teams in each league possess the two best winning percentages in their respective league after the three
division winners. The wild card was first instituted in MLB in 1994, with one wild - card team per league advancing to the Division Series in the postseason to
face a division winner. In 2012, the system was modified to add a second wild - card team per league and pit each league's wild - card teams against each other
in a play - in game -- the MLB wild - card game -- the winner of which would then advance to the Division Series and play the team with the best record. This
system ensures that the team with the second - best record in each league, after the three division winners and the team with the first - best record in the
league that is a non-division winner, will also get a postseason berth, even if it is n't a division champion.
</item 31>

<item 32>
LeBron James
LeBron Raymone James Sr. (/ ləˈbrɒn /; born December 30, 1984) is an American professional basketball player for the Los Angeles Lakers of the National
Basketball Association (NBA). Often considered the best basketball player in the world and regarded by some as the greatest player of all time, James' NBA
accomplishments are extensive and include four NBA Most Valuable Player Awards, three NBA Finals MVP Awards, two Olympic gold medals, three All - Star Game MVP
awards, and an NBA scoring title. He is the all - time NBA playoffs scoring leader and has amassed fourteen NBA All - Star Game appearances, twelve All - NBA
First Team designations, and five All - Defensive First Team honors.
</item 32>

<item 33>
Buster Posey
308 Hits 1,160 Home runs 128 Runs batted in 594 Teams San Francisco Giants (2009 -- present) Career highlights and awards 5 × All - Star (2012, 2013, 2015 --
2017) 3 × World Series champion (2010, 2012, 2014) NL MVP (2012) NL Rookie of the Year (2010) 3 × Silver Slugger Award (2012, 2014, 2015) Gold Glove Award
(2016) NL Hank Aaron Award (2012) NL Comeback Player of the Year (2012) NL batting champion (2012) Golden Spikes Award (2008) Dick Howser Trophy (2008) Medals
(hide) Men's baseball Representing United States World Baseball Classic 2017 Los Angeles Team
</item 33>

<item 34>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 34>

<item 35>
2003 World Series
The 2003 World Series was the championship series of Major League Baseball's (MLB) 2003 season. The 99th edition of the World Series, it was a best - of - seven
playoff between the National League (NL) champion Florida Marlins and the American League (AL) champion New York Yankees; the Marlins defeated the heavily
favored Yankees, four games to two. The series was played from October 18 -- 25, 2003. This is the most recent Series in which the losing team outscored the
winning team; the Yankees lost, despite outscoring the Marlins 21 -- 17 in the Series. This was the Marlins' second World Series championship win, having won
their first in 1997. As of 2017, this is the Marlins' last appearance not only in the World Series, but in the postseason at all.
</item 35>

<item 36>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 36>

<item 37>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 37>

<item 38>
Major League Baseball
Major League Baseball (MLB) is a professional baseball organization, the oldest of the four major professional sports leagues in the United States and Canada. A
total of 30 teams play in the National League (NL) and American League (AL), with 15 teams in each league. The NL and AL operated as separate legal entities
from 1876 and 1901 respectively. After cooperating but remaining legally separate entities since 1903, the leagues merged into a single organization led by the
Commissioner of Baseball in 2000. The organization also oversees Minor League Baseball, which comprises about 240 teams affiliated with the Major League clubs.
With the World Baseball Softball Confederation, MLB manages the international World Baseball Classic tournament.
</item 38>

<item 39>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 39>

<item 40>
Willie Mays
Mays won two National League (NL) Most Valuable Player (MVP) awards, ended his career with 660 home runs - third at the time of his retirement and currently
fifth all - time - and won a record - tying 12 Gold Glove awards beginning in 1957, when the award was introduced.
</item 40>

<item 41>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 41>

<item 42>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Cleveland Cavaliers Position Small forward League NBA (1984 - 12 - 30) December 30, 1984 (age 33) Akron,
Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron, Ohio)
NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland Cavaliers
2010 -- 2014 Miami Heat 2014 -- present Cleveland Cavaliers Career highlights and awards 3 × NBA champion (2012, 2013, 2016) 3 × NBA Finals MVP (2012, 2013,
2016) 4 × NBA Most Valuable Player (2009, 2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008,
</item 42>

<item 43>
Kobe Bryant
5 × NBA champion (2000 -- 2002, 2009, 2010) 2 × NBA Finals MVP (2009, 2010) NBA Most Valuable Player (2008) 18 × NBA All - Star (1998, 2000 -- 2016) 4 × NBA All
- Star Game MVP (2002, 2007, 2009, 2011) 11 × All - NBA First Team (2002 -- 2004, 2006 -- 2013) 2 × All - NBA Second Team (2000, 2001) 2 × All - NBA Third Team
(1999, 2005) 9 × NBA All - Defensive First Team (2000, 2003, 2004, 2006 -- 2011) 3 × NBA All - Defensive Second Team (2001, 2002, 2012) 2 × NBA scoring champion
(2006, 2007) NBA Slam Dunk Contest champion (1997) NBA All - Rookie Second Team (1997) Naismith Prep Player of the Year (1996)
</item 43>

<item 44>
Exhibition game
It also used to be commonplace to have a team play an exhibition against Minor League affiliates during the regular season, but worries of injuries to players,
along with travel issues, have made this very rare. Exhibitions between inter-city teams in different leagues, like Chicago's Crosstown Classic and New York's
Subway Series which used to be played solely as exhibitions for bragging rights are now blended into interleague play. The annual MLB All-Star Game, played in
July between players from AL teams and players from NL teams, was long considered an exhibition match, but as of 2003 this status was questioned because the
league whose team wins the All-Star game has been awarded home field advantage for the upcoming World Series.
</item 44>

<item 45>
2017 NBA Finals
The 2017 NBA Finals was the championship series of the National Basketball Association (NBA)'s 2016 -- 17 season and conclusion of the season's playoffs. The
Western Conference champion Golden State Warriors defeated the defending NBA champion and Eastern Conference champion Cleveland Cavaliers 4 games to 1. This
Finals was the first time in NBA history the same two teams had met for a third consecutive year. The Cavaliers sought to repeat as champions after winning the
championship in 2016, while the Warriors won the first meeting in 2015. Golden State earned home court advantage with a 2016 -- 17 regular season record of 67
-- 15, while Cleveland finished the regular season with a 51 -- 31 record. The Warriors entered the 2017 Finals after becoming the first team in NBA playoff
history to start 12 -- 0, while the Cavaliers entered the 2017 Finals with a 12 -- 1 record during the first three rounds of the postseason. The Warriors' 15 --
0 start in the playoffs is the most consecutive postseason wins in NBA history and their 16 -- 1 record is the best winning percentage (. 941) in NBA Playoff
history.
</item 45>

<item 46>
Exhibition game
Several MLB teams used to play regular exhibition games during the year against nearby teams in the other major league, but regular-season interleague play has
made such games unnecessary. The two Canadian MLB teams, the Toronto Blue Jays of the American League and the Montreal Expos of the National League, met
annually to play the Pearson Cup exhibition game; this tradition ended when the Expos moved to Washington DC for the 2005 season. Similarly, the New York
Yankees played in the Mayor's Trophy Game against various local rivals from 1946 to 1983.
</item 46>

<item 47>
2017 Major League Baseball All-Star Game
The 2017 Major League Baseball All - Star Game was the 88th edition of the Major League Baseball All Star Game. The game was hosted by the Miami Marlins and was
played at Marlins Park on July 11, 2017. It was televised nationally by Fox. The game was the first since 2002 whose outcome did not determine home - field
advantage for the World Series; instead, the team with the better regular - season record will have home - field advantage. The Marlins were announced as the
hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred; the game was the Marlins' first time hosting, leaving the Tampa Bay Rays as the
only MLB franchise not to have hosted an All - Star game.
</item 47>

<item 48>
2002 World Series
The 2002 World Series was the championship series of Major League Baseball (MLB)'s 2002 season. The 98th edition of the World Series, it was a best - of - seven
playoff between the American League (AL) champion Anaheim Angels and the National League (NL) champion San Francisco Giants; the Angels defeated the Giants,
four games to three, to win their first World Series championship. The series was played from October 19 -- 27, 2002, at Pacific Bell Park in San Francisco and
Edison International Field of Anaheim in Anaheim.
</item 48>

<item 49>
2017–18 NBA season
The 2017 -- 18 NBA season will be the 72nd season of the National Basketball Association (NBA). The regular season will begin on October 17, 2017, earlier than
previous seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosting a game
against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played
on February 18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14,
2018.
</item 49>
=== END ITEM id=00bbfafba4ab0775 ===

=== ITEM id=bce2241ae411c806 ===
Gold sentences and facts:
Sentence 0: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 0.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 0.1: Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810.
  Fact 0.2: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 0.3: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 0.4: A decade after the 1973 oil crisis, Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 0.5: Honda, Toyota and Nissan opened US assembly plants after the 1973 oil crisis.
  Fact 0.6: Honda, Toyota and Nissan established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
Sentence 1: A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales for the F - Sport variants starting in July of the same year.
  Fact 1.0: A facelift was designed through late 2010.
  Fact 1.1: The facelift was patented on 7 January 2011 under design registration number 001845801 - 0004.
  Fact 1.2: The facelift was unveiled at the March 2012 Geneva Motor Show.
  Fact 1.3: The facelift included new wheels, interior colors, new head and tail lamps and new grilles.
  Fact 1.4: The facelift introduced new LED running lights.
  Fact 1.5: The F Sport was introduced, with a honeycomb grille, 8-speed automatic transmission, and a unique sporty interior.
  Fact 1.6: In the US, the new model uses the Lexus Enform telematics system.
  Fact 1.7: The Lexus Enform telematics system in the US includes the Safety Connect SOS system and Shazam tagging.
  Fact 1.8: Sales began worldwide in April 2012 for the RX 350 and RX 450h.
  Fact 1.9: Sales of the F Sport variants started in July 2012.
Sentence 2: Watanabe, who earned a degree in economics from Tokyo's Keio University, joined Toyota upon graduating from that university in 1964.
  Fact 2.0: Watanabe earned a degree in economics from Tokyo's Keio University.
  Fact 2.1: Watanabe joined Toyota upon graduating from Keio University in 1964.

Retrieved items:
<item 1>
Scion bbX
The Scion bbX was first concept car to be revealed by Toyota for its daughter company, Scion. The concept was first shown at the New York International Auto
Show in 2003. As shown at the motor show, the bbX is very similar to the design of the Scion xB, sold for two generations from 2003 to 2015.
</item 1>

<item 2>
Lexus RX
A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the
March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F
Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform
telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales
for the F - Sport variants starting in July of the same year.
</item 2>

<item 3>
Automeccanica
Automeccanica was a Greek automobile producing company. Founded in 1979, it was one of the companies that produced the "passenger-utility" type of vehicle
popular in Greece at the time for tax categorization reasons. Its creators were former executives of "Autokinitoviomihania Ellados" (meaning 'Greek Car
Industry') a company founded in 1975 to also produce vehicles of this type – it assembled Italian Fissore models based on Fiat products, as well as other Fiat
models and variants. Automeccanica followed a different path, building the "Zebra" model, a passenger-utility car based on the "Daihatsu Charade", as well as
assembling the "Charade" itself. In 1985, when the law favoring the "Zebra"-type vehicles changed, Automeccanica stopped its production (after about 2,000 units
had been built) and started licence production of the Soviet Lada Niva model, while it developed its own cabrio-version of the car.
</item 3>

<item 4>
Automotive industry
Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5
Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France
3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China
1,715,871
</item 4>

<item 5>
Infiniti Q45
The Infiniti Q45 is a full-size luxury car which was sold by Nissan's Infiniti brand from 1989 until 2006. It is a rear wheel drive, four-door sedan powered by
a V8 engine. Early generations were based on the automaker's Japanese-market flagship sedan, the Nissan President, while models produced after 1996 were based
on the slightly smaller Nissan Cima. Exports of the Q45 ceased after 2006, but the Cima continued to be sold in Japan until August 2010, when production of both
the Cima and President ended.
</item 5>

<item 6>
Datsun 1500, 1600, 2000 Roadster
The Datsun 1500/1600/2000 Roadster, also known as the Datsun Fairlady in certain markets, is a sports car produced by Datsun in Japan from 1961 to 1970. It made
its debut at the Tokyo Motor show in 1961, several months before the roll-out of the MGB.
</item 6>

<item 7>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
</item 7>

<item 8>
Nissan Rogue
Nissan Rogue 2014 S AWD Overview Production 2013 -- present Assembly Smyrna, Tennessee, United States (Nissan USA) Designer Keisuke Otsuki Body and chassis
Platform Nissan CMF platform (CMF - CD) Related Nissan Rogue Nissan Qashqai Renault Koleos Powertrain Engine Petrol 2.0 L MR20DD 143 hp (106 kW) I4 (144 hp for
X-Trail Hybrid) 2.5 L QR25DE 170 hp (126 kW) I4 Diesel 2.0 L 177 bhp (130kW) I4) 1.6 L Y9M 130 bhp (96 kW) I4 Transmission 6 - speed manual 6 - speed automatic
CVT Dimensions Wheelbase 2,705 mm (106.5 in) Length 4,641 mm (182.7 in) Width 1,820 mm (71.65 in) Height 1,709 mm (67.3 in) Chronology Predecessor Nissan
Qashqai + 2 (7 passenger models only)
</item 8>

<item 9>
Kawasaki MULE
Kawasaki MULE Kawasaki MULE 3010 Diesel Overview Manufacturer Kawasaki Heavy Industries Motorcycle & Engine Production 1988 -- present Body and chassis Class
UTV Body style Open cab utility vehicle
</item 9>

<item 10>
Scion Fuse
The Scion Fuse is a concept car created under one of Toyota's brands, Scion. The Fuse was built by Five Axis Models in Huntington Beach, CA with assistance from
MillenWorks. It was first introduced at the 2006 New York International Auto Show. According to Scion, the Fuse is a 2-door coupe with 4 seats and swan doors
for clearer ground clearance.
</item 10>

<item 11>
Nissan Armada
On February 10, 2016, Nissan unveiled the second generation Armada at the Chicago Auto Show, and went on sale in August 2016 as a 2017 model. This version is
based on the Nissan Patrol and Infiniti QX80, and is assembled in Japan, except for the Endurance V8 engine, which is assembled in Decherd, Tennessee. The
Armada grew in length and width, but the wheelbase and height were moderately reduced. In addition to the Endurance V8, a seven - speed transmission was
introduced to improve fuel economy, acceleration and torque, along with an increase in horsepower from 317 to 390 hp at 5,200 rpm. The exterior moderately
differs from the updated Patrol, that was introduced in early 2014. As with the previous generation, the Armada continued to offer 2WD and 4WD and available in
SV, SL, and Platinum trims.
</item 11>

<item 12>
Datsun DC-3
The Datsun DC-3 was a lightweight automobile produced by Nissan and sold under the Datsun brand in 1952. The series was a predecessor to the Fairlady sports
cars, and succeeded the pre-war Road Star. It was powered by the 860 cc Nissan D10 straight-four engine which produced and could propel the DC-3 to . The side
badges read "Datsun 20" ("20" meaning 20PS). Leaf springs were used in the suspension, and a three-speed manual transmission was specified. Four people could
ride in the DC-3. Only 50 DC-3s were ever built; of these, 30 were sold (the remaining cars were converted back into trucks). A variant of the DC-3 was the
Datsun 5147 pickup.
</item 12>

<item 13>
Duesenberg Model J
The Duesenberg Model J is a luxury automobile made by Duesenberg. Intended to compete with the most luxurious and powerful cars in the world, it was introduced
in 1928, the year before the stock market crash that led to the Great Depression. The Model J, available with a supercharger after 1932, was sold until 1937.
</item 13>

<item 14>
Adidas Yeezy
The Yeezy Boost 350 V2 ``Beluga ''was revealed at the Yeezy Season 3 show and was released on September 24, 2016. It is considered a remake of the previous
Yeezy Boost 350 and features several outer changes, such as a different pattern, removed heel tab, and a large stripe running around the outer side of the shoe
with the characters`` SPLY - 350''. The sole also has been updated to be transparent and features full - length visibility of the boost material midsole through
a grid - pattern opening on the outsole. September 24, 2016, was the release date of the Yeezy Boost V2 ``Beluga ''. It featured an all Grey outsole and
primeknit, with a large colored orange stripe with the words`` SPLY - 350''. On November 23, 2016, three new colorways released, ``Copper '',`` Green'', and
``Red '', featuring an all black outsole and primeknit, with a large colored stripe with the words`` SPLY - 350''.
</item 14>

<item 15>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 15>

<item 16>
Lincoln Town Car
Lincoln Town Car Overview Manufacturer The Lincoln Motor Company (Ford Motor Company) Production 1980 -- 2011 Model years 1981 -- 2011 Body and chassis Class
Full - size luxury car (F) Layout FR layout Platform Ford Panther platform Related Mercury Grand Marquis Ford Crown Victoria Chronology Predecessor Lincoln
Continental (1980) Successor Lincoln MKS (full - size sedan) Lincoln Continental (2017)
</item 16>

<item 17>
Delage
Delage was a French luxury automobile and racecar company founded in 1905 by Louis Delage in Levallois-Perret near Paris; it was acquired by Delahaye in 1935
and ceased operation in 1953.
</item 17>

<item 18>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 18>

<item 19>
Acura Legend
The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand,
Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the
Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the
North American version of the KA9 series Honda Legend.
</item 19>

<item 20>
Toyopet Master
The Toyopet Master range also included the Masterline RR16 pickup, the Masterline RR17 van and the Masterline RR19 double pickup (with two rows of seats). They
were introduced in November 1955, originally only as a single-cab pickup and a van. The double pickup was added in August 1956, around which time the engine was
upgraded to provide . These replaced the SG commercial models and were the first car-based trucks to enter production in Japan. The Masterline commercial models
were carried over after the discontinuation of the Master. They were built until replaced by a new Crown-based Masterline in March 1959, for the Toyota Store
sales channel. A smaller Coronaline version was also developed to be sold through Toyopet dealers.
</item 20>

<item 21>
Infiniti Kuraza
The Infiniti Kuraza is a concept car designed by Nissan, under the Infiniti brand at the Nissan Technical Center in Atsugi, Japan, headed by product design
director Kojii Nagano. It made its world debut in Detroit, at the 2005 North American International Auto Show. The Infiniti Kuraza ultimately never made it to
production.
</item 21>

<item 22>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 22>

<item 23>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 23>

<item 24>
Bristol 406
The Bristol 406 was a luxury car produced between 1958 and 1961 by British manufacturer Bristol Aeroplane Co. Their cars were constructed to very high
engineering standards and were intended to be long-lasting to justify their very high price. Buyers might arrange considerable changes to the specification of
their own particular vehicle. Bristol Aeroplane's car division later became Bristol Cars.
</item 24>

<item 25>
Acura EL
The Acura EL is a subcompact executive car that was built at Honda's Alliston, Ontario, plant, and also the first Acura built in Canada. The EL is a
badge-engineered Honda Civic with a higher level of features.
</item 25>

<item 26>
Nissan Rogue
The Nissan Rogue is a compact crossover SUV produced by the Japanese automaker Nissan. It made its debut in October 2007 for the 2008 model year. The current
model, the second generation launched in 2013, is the North American version of the Nissan X-Trail. It is currently Nissan's best - selling vehicle in the
United States.
</item 26>

<item 27>
Hyundai Universe
The Hyundai Universe (hangul:현대 유니버스) is a heavy-duty luxury coach built by Hyundai Motor Company. It is primarily available as luxury hi-classic tourist buses.
</item 27>

<item 28>
Hino Dutro
The Hino Dutro () is a light commercial truck shared with the Toyota Dyna, manufactured by Hino Motors. Like the Dyna and its twin Toyoace, the Dutro is built
on the U300 platform for standard cab, or U400 platform for the wide cab and offered in many different chassis type suitable for different purposes. The Dutro
took over from the earlier Ranger 2 (and Ranger 3), a badge-engineered version of Daihatsu's Delta series. Outside of Japan, it is also known as the '300
series'.
</item 28>

<item 29>
Toyota
From September 1947, Toyota's small - sized vehicles were sold under the name ``Toyopet ''(トヨペット). The first vehicle sold under this name was the Toyopet SA,
but it also included vehicles such as the Toyopet SB light truck, Toyopet Stout light truck, Toyopet Crown, Toyopet Master, and the Toyopet Corona. The word``
Toyopet (Japanese article)'' was a nickname given to the Toyota SA due to its small size, as the result of a naming contest the Toyota Company organized in
1947. However, when Toyota eventually entered the American market in 1957 with the Crown, the name was not well received due to connotations of toys and pets.
The name was soon dropped for the American market, but continued in other markets until the mid-1960s.
</item 29>

<item 30>
Scion xD
The Scion xD is a five-door subcompact hatchback marketed in the U.S. and Canada by Japanese manufacturer Toyota beginning with the 2008 model year — replacing
the xA. The Scion xD and the second generation xB were first shown to the public on February 8, 2007 at the Chicago Auto Show. The xD appeared in Scion
showrooms in mid-2007 in the USA and in 2011 for Canada. The Scion xD was discontinued in 2014, and was succeeded by the Toyota C-HR in 2017.
</item 30>

<item 31>
Acura RDX
Second generation Acura RDX 2013 Acura RDX Overview Production Mar 2012 -- present Model years 2013 -- present Assembly East Liberty, Ohio, United States East
Liberty Auto Plant Powertrain Engine 3.0 L J30Y1 V6 (China Only) 3.5 L J35Y V6 Transmission 6 - speed automatic Dimensions Wheelbase 105.7 inches (9 foot 6
inches Length 183.7 inches (16 ft 7 inches Width 73 inches (6 foot 7 inches) Height 64.2 inches (5 foot 8 inches Curb weight 3,717 lb (1,686 kg) (FWD) 3,838 lb
(1,741 kg) (AWD)
</item 31>

<item 32>
Mercedes-Benz G-Class
The Mercedes - Benz G - Class, sometimes called G - Wagen (short for Geländewagen, ``cross country vehicle ''), is a mid-size four - wheel drive luxury SUV
manufactured by Magna Steyr (formerly Steyr - Daimler - Puch) in Austria and sold by Mercedes - Benz. In certain markets, it has been sold under the Puch name
as Puch G. The G - wagen is characterised by its boxy styling and body - on - frame construction. It uses three fully locking differentials, one of the few
vehicles to have such a feature. Despite the introduction of an intended replacement, the unibody SUV Mercedes - Benz GL - Class in 2006, the G - Class is still
in production and is one of the longest produced Mercedes - Benz in Daimler's history, with a span of 35 years. Only the Unimog surpasses it.
</item 32>

<item 33>
Mercedes-Benz G-Class
The Mercedes - Benz G - Class, sometimes called G - Wagen (short for Geländewagen, ``cross country vehicle ''), is a mid-size four - wheel drive luxury SUV
manufactured by Magna Steyr (formerly Steyr - Daimler - Puch) in Austria and sold by Mercedes - Benz. In certain markets, it has been sold under the Puch name
as Puch G. The G - wagen is characterized by its boxy styling and body - on - frame construction. It uses three fully locking differentials, one of the few
vehicles to have such a feature. Despite the introduction of an intended replacement, the unibody SUV Mercedes - Benz GL - Class in 2006, the G - Class is still
in production and is one of the longest produced Mercedes - Benz in Daimler's history, with a span of 35 years. Only the Unimog surpasses it.
</item 33>

<item 34>
Pontiac Bonneville Special
The Pontiac Bonneville Special is a purpose-built concept car unveiled at the General Motors Motorama in 1954, the first 2-seater sports car Pontiac had ever
produced. Conceived by renowned designer Harley J. Earl and hand built by Homer C. LaGassey Jr. and Paul Gilland, the "Special" is a grand touring sport coupé
that incorporated innovative styling like a Plexiglas canopy with gull-wing windows on a sleek fiberglass body. The name "Bonneville" was meant to convey high
performance, inspired by a trip Earl had taken to Bonneville Salt Flats in Utah to observe speed trials there. It was the first GM vehicle to carry the name,
subsequently given to the Division's full-size performance car, the Bonneville, which carried it for 47 years.
</item 34>

<item 35>
Acura MDX
The Acura MDX, or Honda MDX as known in Japan and Australia (only the first generation was imported), is a mid-size three-row luxury crossover, produced by the
Japanese automaker Honda under its Acura luxury nameplate since 2000. The alphanumeric moniker stands for "Multi-Dimensional luxury". According to Honda, the
MDX is the best-selling three-row luxury crossover of all time, with cumulative U.S. sales expected to surpass 700,000 units before the end of 2014. It has
ranked as the second-best selling luxury crossover after the Lexus RX, which offers only two rows of seats.
</item 35>

<item 36>
Katsuaki Watanabe
Watanabe, who earned a degree in economics from Tokyo's Keio University, joined Toyota upon graduating from that university in 1964.
</item 36>

<item 37>
General Motors EN-V
Designed for urban environments and around an extrapolation of the P.U.M.A. prototype announced by GM and Segway in 2009, the EN-V was unveiled at the joint GM
& SAIC pavilion at the Expo 2010 in Shanghai from 1 May through 31 October 2010. Three different vehicles are showcased, 笑 "Xiao" (Laugh), 骄 "Jiao" (Pride) and
妙 "Miao" (Magic).
</item 37>

<item 38>
Jaguar E-Pace
The Jaguar E-Pace is a subcompact luxury crossover SUV produced by the British car manufacturer Jaguar Land Rover (JLR). It was officially revealed on 13 July
2017.
</item 38>

<item 39>
Toyopet Master
The Toyopet Master, introduced in January 1955, is a passenger car that was an update to the SF/RH model with a modernized body. As for its predecessor, it has
a ladder frame with leaf sprung front and rear axles. The Toyopet Master was an evolution of an earlier Toyota sedan called the Toyota SF/RH model (also known
as the Super), and was sold in parallel with the first Toyota Crown. The more conservative Master was introduced as a frugally equipped version meant for taxi
usage. The Master and Crown shared the same R-series engine, which produces in the Master. It was sold at a chain of Toyota Japan dealerships called "Toyota
Store", next to the more upscale Crown, which was intended as a private purchase alternative to the Master.
</item 39>

<item 40>
Datsun Sports
The Datsun Sports (called Datsun Fairlady in the Japanese and Australian markets), was a series of roadsters produced by Nissan in the 1960s. The series was a
predecessor to the Z-car in the Fairlady line, and offered a competitor to the European MG, Triumph, Fiat and Alfa Romeo sports cars. The line began with the
1959 S211 and continued through 1970 with the SP311 and SR311 lines.
</item 40>

<item 41>
Datsun
Datsun (, ) is an automobile brand owned by Nissan. Datsun's original production run began in 1931. From 1958 to 1986, only vehicles exported by Nissan were
identified as Datsun. By 1986 Nissan had phased out the Datsun name, but re-launched it in June 2013 as the brand for low-cost vehicles manufactured for
emerging markets.
</item 41>

<item 42>
Nissan Fuga
The Nissan Fuga (Japanese: 日産・フーガ "Nissan Fūga") is a mid-size luxury sedan produced by Japanese automaker Nissan since October 2004. It is built on a wider,
stretched wheelbase version of the Nissan FM platform. After the Nissan Cima and Nissan President were discontinued in August 2010, the Fuga became Nissan's
flagship vehicle. In North America and Europe, the Fuga is sold as the second and third-generation Infiniti M (Q70 from 2014), where it has been the flagship of
the Infiniti luxury division of Nissan since 2006.
</item 42>

<item 43>
Nissan Actic
The Nissan Actic was a concept car design study by Nissan Design America in La Jolla, California, and presented at the 2004 North American International Auto
Show. The vehicle itself is a crossover SUV style, with smooth, bullet-shaped bodywork that looks vaguely like a small Nissan Murano.
</item 43>

<item 44>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 44>

<item 45>
1973 oil crisis
The crisis reduced the demand for large cars. Japanese imports, primarily the Toyota Corona, the Toyota Corolla, the Datsun B210, the Datsun 510, the Honda
Civic, the Mitsubishi Galant (a captive import from Chrysler sold as the Dodge Colt), the Subaru DL, and later the Honda Accord all had four cylinder engines
that were more fuel efficient than the typical American V8 and six cylinder engines. Japanese imports became mass-market leaders with unibody construction and
front-wheel drive, which became de facto standards.
</item 45>

<item 46>
Ferrari 575M Maranello
The Ferrari 575M Maranello (Type F133) is a two-seat, two-door, grand tourer manufactured by Italian automobile manufacturer Ferrari. Launched in 2002, it is
essentially an updated 550 Maranello featuring minor styling changes from Pininfarina. The 575M was replaced by the 599 GTB in the first half of 2006.
</item 46>

<item 47>
HPD ARX-03
The HPD ARX-03a, ARX-03b, and ARX-03c are Le Mans Prototypes race cars developed by Honda Performance Development in 2012. The 03a model utilizes a Honda V8
engine for use in the LMP1 category, while the 03b uses a turbocharged V6 engine for the LMP2 category. Three teams have already announced their use of the
ARX-03 in the FIA World Endurance Championship and the American Le Mans Series, as well as at the 24 Hours of Le Mans. Muscle Milk Pickett Racing have purchased
an 03a for use in the American Le Mans Series, joined by two 03bs for Level 5 Motorsports. In the FIA World Endurance Championship, Strakka Racing and JRM
Racing will campaign a single 03a each, joined by a single-car 03b entry by Starworks Motorsport in LMP2.
</item 47>

<item 48>
Toyota Racing Development
Toyota Racing Development (also known by its abbreviation TRD) is the in - house tuning shop for all Toyota, Lexus and formerly Scion cars. TRD is responsible
both for improving street cars for more performance and supporting Toyota's racing interests around the world. TRD produces various tuning products and
accessories, including performance suspension components, superchargers, and wheels. TRD parts are available through Toyota dealers, and are also available as
accessories on brand - new Toyotas and Scions. Performance parts for Lexus vehicles are now labeled as F - Sport and performance Lexus models are labeled F to
distinguish Lexus's F division from TRD.
</item 48>

<item 49>
Genesis Motor
Genesis Motors is the luxury vehicle division of the South Korean vehicle manufacturer Hyundai Motor Group. Initially envisioned along with the plan for
Hyundai's new luxury sedan Hyundai Genesis in 2004, the Genesis brand was officially announced as a standalone marque on 4 November 2015.
</item 49>

<item 50>
Infiniti J30
The Infiniti J30, or Nissan Leopard J Ferie in Japan, was a rear wheel drive luxury car. The J30 went into production on April 7, 1992 as a 1993 model to
replace the M30 (which was a coupe), and was launched in the United States after its competitor, the Lexus GS. The car was designed to slot between the smaller
G20 and the larger Q45, as Infiniti's first mid-size sedan to compete directly with the Acura Legend. Also, it was fairly small but featured rounded styling
uncharacteristic of the crowded executive car class, that is now reminiscent of a four-door coupé. Chief designer for the J30 was Jerry Hirshberg, president of
Nissan Design International (NDI) and exterior designer Doug Wilson in 1988-1989. Design work was frozen in 1989. In a promotional video produced in 1994, it
was referred to as a "personal luxury sedan" as attempt to define it as a four-door coupé. It has the round looks of the Nissan Altima/Bluebird U13.
</item 50>
=== END ITEM id=bce2241ae411c806 ===
