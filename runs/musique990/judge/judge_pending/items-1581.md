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

=== ITEM id=f613897d1bed7675 ===
Gold sentences and facts:
Sentence 0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 0.0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx.
  Fact 0.1: The New York Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 0.2: The New York Yankees are one of two major league clubs based in New York City.
  Fact 0.3: The other major league club based in New York City is the National League (NL)'s New York Mets.
  Fact 0.4: In the season (year omitted in source), the club began play in the AL as the Baltimore Orioles.
  Fact 0.5: The early Baltimore Orioles had no relation to the modern Baltimore Orioles.
  Fact 0.6: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 0.7: Frank Farrell and Bill Devery moved the franchise to New York City.
  Fact 0.8: Frank Farrell and Bill Devery renamed the club the New York Highlanders.
  Fact 0.9: The Highlanders were officially renamed the Yankees in the year omitted in source.
Sentence 1: As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981, 1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees were father and son (Ken Griffey Sr. and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015. Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
  Fact 1.0: As of 2018, NL players have won the award 27 times, including one award shared by two players.
  Fact 1.1: As of 2018, AL players have won the award 30 times.
  Fact 1.2: Baltimore Orioles players have won the most awards for a single franchise, with six.
  Fact 1.3: Players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are tied for the most in the NL, with five each.
  Fact 1.4: Five players have won the award twice.
  Fact 1.5: Willie Mays won the award in 1963 and 1968.
  Fact 1.6: Steve Garvey won the award in 1974 and 1978.
  Fact 1.7: Gary Carter won the award in 1981 and 1984.
  Fact 1.8: Cal Ripken, Jr. won the award in 1991 and 2001.
  Fact 1.9: Mike Trout won the award in 2014 and 2015.
  Fact 1.10: The award has been shared by multiple players once.
  Fact 1.11: Bill Madlock and Jon Matlack shared the award in 1975.
  Fact 1.12: Two players have won the award for a game in which their league lost.
  Fact 1.13: Brooks Robinson won the award for a game in which his league lost, in 1966.
  Fact 1.14: Carl Yastrzemski won the award for a game in which his league lost, in 1970.
  Fact 1.15: One pair of awardees were father and son: Ken Griffey Sr. and Ken Griffey Jr.
  Fact 1.16: Another pair of awardees were brothers: Roberto Alomar and Sandy Alomar, Jr.
  Fact 1.17: Mike Trout of the Los Angeles Angels of Anaheim became the first player ever to win the MVP award in back-to-back years in the 86-year history of the MLB All-Star Game.
  Fact 1.18: Mike Trout won the All-Star Game MVP award in both 2014 and 2015.
  Fact 1.19: Alex Bregman of the Houston Astros is the most recent MLB All-Star Game MVP, winning the award in 2018.
  Fact 1.20: Only six players have won the MVP award in the only All-Star Game in which they appeared.
  Fact 1.21: The six players who won the MVP award in the only All-Star Game they appeared in are LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
Sentence 2: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 2.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 2.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 2.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8.
  Fact 2.3: The Boston Red Sox played in the first World Series.
  Fact 2.4: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 2.5: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 2.6: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 18 World Series and won 6.
  Fact 2.7: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.
Sentence 3: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 3.0: MVP voting takes place before the postseason.
  Fact 3.1: The MVP results are not announced until after the World Series.
  Fact 3.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 3.3: The BBWAA reduced the number of writers polled to two per league city in 1961.
  Fact 3.4: The BBWAA does not offer a clear-cut definition of what 'most valuable' means.
  Fact 3.5: The BBWAA leaves the judgment of what 'most valuable' means to the individual voters.

Retrieved items:
<item 1>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 1>

<item 2>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series was played between October
24 and November 1. It was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL) champion
Houston Astros. It was sponsored by the internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 2>

<item 3>
Barry Bonds
298 Home runs 762 Hits 2,935 Runs batted in 1,996 Stolen bases 514 Teams Pittsburgh Pirates (1986 -- 1992) San Francisco Giants (1993 -- 2007) Career highlights
and awards 14 × All - Star (1990, 1992 -- 1998, 2000 -- 2004, 2007) 7 × NL MVP (1990, 1992, 1993, 2001 -- 2004) 8 × Gold Glove Award (1990 -- 1994, 1996 --
1998) 12 × Silver Slugger Award (1990 -- 1994, 1996, 1997, 2000 -- 2004) 3 × NL Hank Aaron Award (2001, 2002, 2004) 2 × NL batting champion (2002, 2004) 2 × NL
home run leader (1993, 2001) NL RBI leader (1993) MLB records 762 career home runs 73 home runs in a season 2,558 career walks 688 career intentional walks
</item 3>

<item 4>
Major League Baseball
Major League Baseball (MLB) is a professional baseball organization, the oldest of the four major professional sports leagues in the United States and Canada. A
total of 30 teams play in the National League (NL) and American League (AL), with 15 teams in each league. The NL and AL operated as separate legal entities
from 1876 and 1901 respectively. After cooperating but remaining legally separate entities since 1903, the leagues merged into a single organization led by the
Commissioner of Baseball in 2000. The organization also oversees Minor League Baseball, which comprises about 240 teams affiliated with the Major League clubs.
With the World Baseball Softball Confederation, MLB manages the international World Baseball Classic tournament.
</item 4>

<item 5>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 5>

<item 6>
List of Major League Baseball single-game home run leaders
Writers of Sporting News described hitting four home runs in a single Major League Baseball (MLB) game as ``baseball's greatest single - game accomplishment ''.
Eighteen players have accomplished the feat to date, the most recent being J.D. Martinez of the Arizona Diamondbacks on September 4, 2017 against the Los
Angeles Dodgers. No player has done this more than once in his career and no player has ever hit more than four in a game. Bobby Lowe was the first to hit four
home runs in a single game, doing so on May 30, 1894. Fans were reportedly so excited that they threw $160 in silver coins ($4,400 today) onto the field after
his fourth home run.
</item 6>

<item 7>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 7>

<item 8>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 8>

<item 9>
Tony Peña
410 Teams As player Pittsburgh Pirates (1980 -- 1986) St. Louis Cardinals (1987 -- 1989) Boston Red Sox (1990 -- 1993) Cleveland Indians (1994 -- 1996) Chicago
White Sox (1997) Houston Astros (1997) As manager Kansas City Royals (2002 -- 2005) As coach New York Yankees (2006 -- 2017) Career highlights and awards 5 ×
All - Star (1982, 1984 -- 1986, 1989) World Series champion (2009) 4 × Gold Glove Award (1983 -- 1985, 1991) AL Manager of the Year (2003) Member of the
Caribbean Baseball Hall of Fame Induction 2016
</item 9>

<item 10>
Atlanta Braves
From 1991 to 2005, the Braves were one of the most successful teams in baseball, winning division titles an unprecedented 14 consecutive times (omitting the
strike - shortened 1994 season in which there were no official division champions), and producing the greatest pitching rotation in the history of baseball. The
Braves won the NL West 1991 -- 93 and the NL East 1995 -- 2005, and they returned to the playoffs as the National League Wild Card in 2010. The Braves advanced
to the World Series five times in the 1990s, winning the title in 1995. Since their debut in the National League in 1876, the franchise has won 17 divisional
titles, 17 National League pennants, and three World Series championships -- in 1914 as the Boston Braves, in 1957 as the Milwaukee Braves, and in 1995 in
Atlanta. The Braves are the only Major League Baseball franchise to have won the World Series in three different home cities.
</item 10>

<item 11>
Major League Baseball wild card
In Major League Baseball (MLB), the wild - card teams are the two teams in each of the two leagues (American and National) that have qualified for the
postseason despite failing to win their division. Both teams in each league possess the two best winning percentages in their respective league after the three
division winners. The wild card was first instituted in MLB in 1994, with one wild - card team per league advancing to the Division Series in the postseason to
face a division winner. In 2012, the system was modified to add a second wild - card team per league and pit each league's wild - card teams against each other
in a play - in game -- the MLB wild - card game -- the winner of which would then advance to the Division Series and play the team with the best record. This
system ensures that the team with the second - best record in each league, after the three division winners and the team with the first - best record in the
league that is a non-division winner, will also get a postseason berth, even if it is n't a division champion.
</item 11>

<item 12>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. Dirk Nowitzki and LeBron James both hold the record for most All - Star Game selections among active players, with 13 selections. Bob
Cousy, John Havlicek, and LeBron James are tied for the most consecutive games actually played, appearing in 13 straight All - Star Games. Tim Duncan also
played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named to All - Star Game rosters, but never
actually played in the game due to injury.
</item 12>

<item 13>
Jackie Robinson
Robinson had an exceptional 10 - year MLB career. He was the recipient of the inaugural MLB Rookie of the Year Award in 1947, was an All - Star for six
consecutive seasons from 1949 through 1954, and won the National League Most Valuable Player Award in 1949 -- the first black player so honored. Robinson played
in six World Series and contributed to the Dodgers' 1955 World Series championship.
</item 13>

<item 14>
Kobe Bryant
5 × NBA champion (2000 -- 2002, 2009, 2010) 2 × NBA Finals MVP (2009, 2010) NBA Most Valuable Player (2008) 18 × NBA All - Star (1998, 2000 -- 2016) 4 × NBA All
- Star Game MVP (2002, 2007, 2009, 2011) 11 × All - NBA First Team (2002 -- 2004, 2006 -- 2013) 2 × All - NBA Second Team (2000, 2001) 2 × All - NBA Third Team
(1999, 2005) 9 × NBA All - Defensive First Team (2000, 2003, 2004, 2006 -- 2011) 3 × NBA All - Defensive Second Team (2001, 2002, 2012) 2 × NBA scoring champion
(2006, 2007) NBA Slam Dunk Contest champion (1997) NBA All - Rookie Second Team (1997) Naismith Prep Player of the Year (1996)
</item 14>

<item 15>
2002 World Series
The 2002 World Series was the championship series of Major League Baseball (MLB)'s 2002 season. The 98th edition of the World Series, it was a best - of - seven
playoff between the American League (AL) champion Anaheim Angels and the National League (NL) champion San Francisco Giants; the Angels defeated the Giants,
four games to three, to win their first World Series championship. The series was played from October 19 -- 27, 2002, at Pacific Bell Park in San Francisco and
Edison International Field of Anaheim in Anaheim.
</item 15>

<item 16>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 16>

<item 17>
Chicago Cubs
In June, 1998 Sammy Sosa exploded into the pursuit of Roger Maris' home run record. Sosa had 13 home runs entering the month, representing less than half of
Mark McGwire's total. Sosa had his first of four multi-home run games that month on June 1, and went on to break Rudy York's record with 20 home runs in the
month, a record that still stands. By the end of his historic month, the outfielder's 33 home runs tied him with Ken Griffey, Jr. and left him only four behind
McGwire's 37. Sosa finished with 66 and won the NL MVP Award.
</item 17>

<item 18>
Willie Mays
Mays won two National League (NL) Most Valuable Player (MVP) awards, ended his career with 660 home runs - third at the time of his retirement and currently
fifth all - time - and won a record - tying 12 Gold Glove awards beginning in 1957, when the award was introduced.
</item 18>

<item 19>
Buster Posey
308 Hits 1,160 Home runs 128 Runs batted in 594 Teams San Francisco Giants (2009 -- present) Career highlights and awards 5 × All - Star (2012, 2013, 2015 --
2017) 3 × World Series champion (2010, 2012, 2014) NL MVP (2012) NL Rookie of the Year (2010) 3 × Silver Slugger Award (2012, 2014, 2015) Gold Glove Award
(2016) NL Hank Aaron Award (2012) NL Comeback Player of the Year (2012) NL batting champion (2012) Golden Spikes Award (2008) Dick Howser Trophy (2008) Medals
(hide) Men's baseball Representing United States World Baseball Classic 2017 Los Angeles Team
</item 19>

<item 20>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 20>

<item 21>
Houston Astros
The Astros clinched their first division title as a member of the American League West division, and first division title overall since 2001. They also became
the first team in Major League history to win three different divisions, the National League West in 1980 and 1986, the National League Central from 1997 --
1999 and 2001, and now the American League West in 2017. On September 29, the Astros won their 100th game of the season, the second time the Astros finished a
season with over 100 wins (the other time was in 1998). They finished 101 -- 61 (with a 21 - game lead in the division), and faced the Red Sox in the second
round of the AL playoffs. The Astros defeated the Red Sox three games to one, and advanced to the American League Championship Series against the New York
Yankees. The Astros won the ALCS four games to three, and advanced to the World Series to play against the Los Angeles Dodgers. The Astros defeated the Dodgers
in the deciding seventh game of the World Series, winning the first championship in franchise history.
</item 21>

<item 22>
NBA Defensive Player of the Year Award
Since its inception, the award has been given to 21 different players. Dikembe Mutombo and Ben Wallace have each won the award a record four times. Dwight
Howard is the only player to ever win the award in three consecutive seasons. Sidney Moncrief, Mark Eaton, Dennis Rodman, Hakeem Olajuwon, Alonzo Mourning, and
Kawhi Leonard have each won it twice. The most recent award recipient is Draymond Green of the Golden State Warriors.
</item 22>

<item 23>
Exhibition game
It also used to be commonplace to have a team play an exhibition against Minor League affiliates during the regular season, but worries of injuries to players,
along with travel issues, have made this very rare. Exhibitions between inter-city teams in different leagues, like Chicago's Crosstown Classic and New York's
Subway Series which used to be played solely as exhibitions for bragging rights are now blended into interleague play. The annual MLB All-Star Game, played in
July between players from AL teams and players from NL teams, was long considered an exhibition match, but as of 2003 this status was questioned because the
league whose team wins the All-Star game has been awarded home field advantage for the upcoming World Series.
</item 23>

<item 24>
2016 Major League Baseball All-Star Game
The 2016 Major League Baseball All - Star Game was the 87th edition of the Major League Baseball All - Star Game. The game was hosted by the San Diego Padres
and was played at Petco Park on July 12, 2016. It was televised nationally on Fox. The American League All - Stars defeated the National League All - Stars by a
score of 4 -- 2 to win home field advantage for the 2016 World Series (which went to the Cleveland Indians). This was also the last time home - field advantage
for the World Series was determined by the outcome of the All - Star Game.
</item 24>

<item 25>
Derek Jeter
310 Hits 3,465 Home runs 260 Runs batted in 1,311 Teams New York Yankees (1995 -- 2014) Career highlights and awards 14 × All - Star (1998 -- 2002, 2004, 2006
-- 2012, 2014) 5 × World Series champion (1996, 1998 -- 2000, 2009) World Series MVP (2000) AL Rookie of the Year (1996) 5 × Gold Glove Award (2004 -- 2006,
2009 -- 2010) 5 × Silver Slugger Award (2006 -- 2009, 2012) 2 × AL Hank Aaron Award (2006, 2009) Roberto Clemente Award (2009) New York Yankees No. 2 retired
New York Yankees captain (2003 -- 2014)
</item 25>

<item 26>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 26>

<item 27>
2003 World Series
The 2003 World Series was the championship series of Major League Baseball's (MLB) 2003 season. The 99th edition of the World Series, it was a best - of - seven
playoff between the National League (NL) champion Florida Marlins and the American League (AL) champion New York Yankees; the Marlins defeated the heavily
favored Yankees, four games to two. The series was played from October 18 -- 25, 2003. This is the most recent Series in which the losing team outscored the
winning team; the Yankees lost, despite outscoring the Marlins 21 -- 17 in the Series. This was the Marlins' second World Series championship win, having won
their first in 1997. As of 2017, this is the Marlins' last appearance not only in the World Series, but in the postseason at all.
</item 27>

<item 28>
No-hitter
There have been two postseason no - hitters in MLB history, one by a pitcher from each league. For the AL, on October 8, 1956, Don Larsen of the New York
Yankees threw a perfect game in Game 5 of that year's World Series against the Brooklyn Dodgers. The feat had nearly been accomplished nine years earlier by the
Yankees' Bill Bevens, who came within one out of a no - hitter (though not a perfect game) against the Brooklyn Dodgers in Game 4 of the 1947 World Series, only
to lose the game on a pinch - hit double by Cookie Lavagetto. There have been other one - hitters in the World Series, with the lone hit coming earlier in the
game than in Bevens' effort. On October 6, 2010, Roy Halladay of the Philadelphia Phillies, in the first postseason appearance of his career, threw the second
no - hitter in postseason history, and first in the NL, in Game 1 of the Phillies' NLDS against the Cincinnati Reds.
</item 28>

<item 29>
Tom Brady
Brady has been honored with four Super Bowl MVP awards (Super Bowl XXXVI, XXXVIII, XLIX, and LI), the most ever by a single player, has won two league MVP
awards (2007 and 2010), has been selected to 12 Pro Bowls, and has led his team to more division titles (14) than any other quarterback in NFL history. As of
the end of the 2016 season, Brady is fourth all - time in career passing yards, fourth in career touchdown passes, and third in career passer rating. His career
postseason record is 25 -- 9, winning more playoff games than any other quarterback, and he has appeared in more playoff games than any player at any position.
Brady has never had a losing season as a starting quarterback in the NFL. His combined regular - season and postseason wins are also the most of any quarterback
in NFL history. Because of his accomplishments and accolades, many analysts and sportswriters consider Brady to be among the greatest quarterbacks of all time.
Due to his late draft selection, Brady is considered to be the biggest ``steal ''in the history of the NFL Draft.
</item 29>

<item 30>
2017 Major League Baseball All-Star Game
The 2017 Major League Baseball All - Star Game was the 88th edition of the Major League Baseball All Star Game. The game was hosted by the Miami Marlins and was
played at Marlins Park on July 11, 2017. It was televised nationally by Fox. The game was the first since 2002 whose outcome did not determine home - field
advantage for the World Series; instead, the team with the better regular - season record will have home - field advantage. The Marlins were announced as the
hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred; the game was the Marlins' first time hosting, leaving the Tampa Bay Rays as the
only MLB franchise not to have hosted an All - Star game.
</item 30>

<item 31>
Boston Red Sox
The Boston Red Sox are an American professional baseball team based in Boston, Massachusetts. The Red Sox compete in Major League Baseball (MLB) as a member
club of the American League (AL) East division. The Red Sox have won nine World Series championships, tied for the third-most of any MLB team, and they have
played in 13. Their most recent appearance and win was in . In addition, they won the American League pennant, but were not able to defend their 1903 World
Series championship when the New York Giants refused to participate in the 1904 World Series. Founded in as one of the American League's eight charter
franchises, the Red Sox' home ballpark has been Fenway Park since . The "Red Sox" name was chosen by the team owner, John I. Taylor, "circa" 1908, following the
lead of previous teams that had been known as the "Boston Red Stockings", including the forerunner of the Atlanta Braves.
</item 31>

<item 32>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 32>

<item 33>
2017 American League Championship Series
The Yankees upset the heavily - favored Cleveland Indians 3 -- 2 in the ALDS to advance. This is the Yankees' 16th appearance in the ALCS, and their second as a
Wild Card. Their last ALCS appearance came in the 2012 American League Championship Series where they got swept by the Detroit Tigers. They had won in eleven of
their previous fifteen appearances. This is the sixth straight year in which an AL East team has made it to the ALCS.
</item 33>

<item 34>
Hart Memorial Trophy
Wayne Gretzky won the award a record nine times during his career, eight consecutively. He has been named MVP more times than any other player in the history of
the other three North American major professional leagues (Major League Baseball (MLB), National Basketball Association, and National Football League). Barry
Bonds is second, having won the MVP award seven times in the MLB. Gretzky and his Edmonton Oilers teammate Mark Messier are the only players to win the Hart
Trophy with more than one team.
</item 34>

<item 35>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 35>

<item 36>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series, it was played between
October 24 and November 1. The series was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL)
champion Houston Astros. It was sponsored by the Internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 36>

<item 37>
Miguel Cabrera
José Miguel Cabrera Torres (born April 18, 1983), commonly known as Miguel Cabrera and nicknamed "Miggy", is a Venezuelan professional baseball player. He is
the first baseman for the Detroit Tigers of Major League Baseball (MLB). Since his debut in 2003 he has been a two-time American League (AL) Most Valuable
Player (MVP) award winner, a four-time AL batting champion, and an 11-time MLB All-Star. He has played at first and third base for most of his major league
career, but primarily played left and right field before 2006. He claimed the 17th MLB Triple Crown in 2012, the first to do so in 45 seasons.
</item 37>

<item 38>
New York Yankees
During the off - season, the Yankees retooled their roster with several star free agent acquisitions, including CC Sabathia, Mark Teixeira, and A.J. Burnett. At
the beginning of the 2009 season, the Yankees opened the new Yankee Stadium, located just a block north on River Avenue from their former home. The Yankees set
a major league record by playing error - free ball for 18 consecutive games from May 14 to June 1, 2009. The Yankees finished first in the AL East. In the ALDS
they defeated the Twins in a sweep before moving on to the ALCS where the Yankees defeated Angels in six games. They defeated the defending champions, the
Philadelphia Phillies, in Game 6 of the World Series 7 -- 3, to take the series 4 -- 2, their 27th World Series title.
</item 38>

<item 39>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 39>

<item 40>
Exhibition game
Several MLB teams used to play regular exhibition games during the year against nearby teams in the other major league, but regular-season interleague play has
made such games unnecessary. The two Canadian MLB teams, the Toronto Blue Jays of the American League and the Montreal Expos of the National League, met
annually to play the Pearson Cup exhibition game; this tradition ended when the Expos moved to Washington DC for the 2005 season. Similarly, the New York
Yankees played in the Mayor's Trophy Game against various local rivals from 1946 to 1983.
</item 40>

<item 41>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. LeBron James holds the record for most All - Star Game selections among active players, with 14 selections. LeBron James also holds the
record for most consecutive games played, with 14. Bob Cousy and John Havlicek are tied for second most consecutive games actually played, appearing in 13
straight All - Star Games. Tim Duncan also played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named
to All - Star Game rosters, but never actually played in the game due to injury.
</item 41>

<item 42>
List of Major League Baseball single-game grand slam leaders
Every team which had a player hit two grand slams won their milestone games. These games have resulted in other single - game MLB records being set due to the
extreme offensive performance. Lazzeri, for example, proceeded to hit a third home run in the game and finished with a total of eleven runs batted in, an
American League record. Fernando Tatís became the only player to hit two grand slams in the same inning, when he attained the milestone, slugging two in the
third inning for the St. Louis Cardinals on April 23, 1999. In achieving the feat, he also set a new major league record with eight runs batted in a single
inning.
</item 42>

<item 43>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 43>

<item 44>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 44>

<item 45>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 45>

<item 46>
Chicago Cubs
In 1984, each league had two divisions, East and West. The divisional winners met in a best-of-5 series to advance to the World Series, in a "2–3" format, first
two games were played at the home of the team who did not have home field advantage. Then the last three games were played at the home of the team, with home
field advantage. Thus the first two games were played at Wrigley Field and the next three at the home of their opponents, San Diego. A common and unfounded myth
is that since Wrigley Field did not have lights at that time the National League decided to give the home field advantage to the winner of the NL West. In fact,
home field advantage had rotated between the winners of the East and West since 1969 when the league expanded. In even numbered years, the NL West had home
field advantage. In odd numbered years, the NL East had home field advantage. Since the NL East winners had had home field advantage in 1983, the NL West
winners were entitled to it.
</item 46>

<item 47>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 47>

<item 48>
Cleveland Cavaliers
LeBron James returned to the Cavs in 2014 -- 15 and led the team back to the playoffs for the first time since 2010, where they claimed their second Eastern
Conference championship. The following season, Cleveland again won the Eastern Conference and returned to the NBA Finals, where they won their first NBA
championship and first major sports title in the city since 1964. The 2016 NBA Finals victory over the Golden State Warriors marked the first time in Finals
history a team had come back to win the series after trailing three games to one. Through the 2016 -- 17 season, the Cavs have made 21 playoff appearances, and
won six Central Division titles, four Eastern Conference titles, and one NBA title.
</item 48>

<item 49>
Kobe Bryant
Bryant was voted the league MVP in 2008 and led his team to the 2008 NBA Finals as the first seed in the Western Conference. In the 2008 Summer Olympics, he won
a gold medal as a member of the U.S. men's basketball team, occasionally referred to as ``The Redeem Team ''. He won another gold medal at the 2012 Summer
Olympics. He led the Lakers to two more championships in 2009 and 2010, winning the Finals MVP award on both occasions.
</item 49>

<item 50>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 50>
=== END ITEM id=f613897d1bed7675 ===

=== ITEM id=78a5e9b6f6e56963 ===
Gold sentences and facts:
Sentence 0: Major Alfred Charles Leopold (Leo) Bennett, MBE born at West Norwood in London on 31 December 1914, and died at Thames Ditton, Surrey, on 24 September 1971, was a first-class cricketer who played for Northamptonshire for three seasons after the Second World War.
  Fact 0.0: Major Alfred Charles Leopold (Leo) Bennett, MBE, was born at West Norwood in London on 31 December 1914.
  Fact 0.1: Major Alfred Charles Leopold (Leo) Bennett, MBE, died at Thames Ditton, Surrey, on 24 September 1971.
  Fact 0.2: Leo Bennett was a first-class cricketer.
  Fact 0.3: Leo Bennett played for Northamptonshire for three seasons after the Second World War.
Sentence 1: Thames Ditton is a suburban village by and on the River Thames, in the Elmbridge borough of Surrey, England. Apart from a large inhabited island in the river, it lies on the southern bank, centred 12.2 miles (19.6 km) southwest of Charing Cross in central London. Thames Ditton is just outside Greater London but within the Greater London Urban Area as defined by the Office for National Statistics. Its clustered village centre and shopping area on a winding High Street is surrounded by housing, schools and sports areas. Its riverside faces the Thames Path and Hampton Court Palace Gardens and golf course in the London Borough of Richmond upon Thames. Its most commercial area is spread throughout its conservation area and contains restaurants, cafés, shops and businesses.
  Fact 1.0: Thames Ditton is a suburban village by and on the River Thames, in the Elmbridge borough of Surrey, England.
  Fact 1.1: Apart from a large inhabited island in the river, Thames Ditton lies on the southern bank.
  Fact 1.2: Thames Ditton is centred 12.2 miles (19.6 km) southwest of Charing Cross in central London.
  Fact 1.3: Thames Ditton is just outside Greater London but within the Greater London Urban Area as defined by the Office for National Statistics.
  Fact 1.4: Thames Ditton's clustered village centre and shopping area on a winding High Street is surrounded by housing, schools and sports areas.
  Fact 1.5: Thames Ditton's riverside faces the Thames Path and Hampton Court Palace Gardens and golf course in the London Borough of Richmond upon Thames.
  Fact 1.6: Thames Ditton's most commercial area is spread throughout its conservation area and contains restaurants, cafés, shops and businesses.

Retrieved items:
<item 1>
Favre Lake (Nevada)
Favre Lake is a glacial tarn in the Ruby Mountains of Elko County, Nevada, United States. It is within the Ruby Mountains Wilderness, which is administered by
the Ruby Mountains Ranger District of the Humboldt-Toiyabe National Forest. The lake is located at the head of Kleckner Canyon, at approximately , and at an
elevation of 9511 feet (2899 m). It has an area of approximately 19 acres (7.7 hectares), and a depth of up to 45 feet (13.7 m). It is one of the sources of
Kleckner Creek, which after exiting the mountains merges with other streams to form the South Fork of the Humboldt River.
</item 1>

<item 2>
East Lake (Oregon)
East Lake is one of the twin lakes that occupy part of the Newberry Crater or caldera in Central Oregon, United States. It is located in the Deschutes National
Forest near the city of La Pine. The caldera was formed over 500,000 years ago from volcanic eruptions. East Lake's water comes from snow melt, rain fall, and
hot springs only. The average depth is , at the deepest point, and covers . East Lake is about higher in elevation and is to the east of its twin, Paulina Lake.
</item 2>

<item 3>
Lee Glacier
Lee Glacier () is a glacier flowing southeast into Jorda Glacier, in the Churchill Mountains, Antarctica. Mount Frost and Mount Coley are located at its head.
The glacier was named in honor of Sandra Lee, a former New Zealand Minister of Conservation, for her contribution to environmental protection in Antarctica and
its surrounding waters.
</item 3>

<item 4>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 4>

<item 5>
Hampton Bluffs
The Hampton Bluffs () are a group of three rock bluffs on the east side of Larsen Inlet, Graham Land, Antarctica. They were mapped from surveys by the Falkland
Islands Dependencies Survey (FIDS) (1960–61), and were named by the UK Antarctic Place-Names Committee for Ian F.G. Hampton, an FIDS physiologist at Hope Bay in
1959 and 1960.
</item 5>

<item 6>
Valdes Peninsula
The coastline is inhabited by marine mammals, like sea lions, elephant seals and fur seals. Southern right whales can be found in Golfo Nuevo and Golfo San
José, protected bodies of water located between the peninsula and the Patagonian mainland. These baleen whales come here between May and December, for mating
and giving birth, because the water in the gulf is quieter and warmer than in the open sea. Orcas can be found off the coast, in the open sea off the peninsula.
In this area, they are known to beach themselves on shore to capture sea lions and elephant seals.
</item 6>

<item 7>
Leo Bennett
Major Alfred Charles Leopold (Leo) Bennett, MBE born at West Norwood in London on 31 December 1914, and died at Thames Ditton, Surrey, on 24 September 1971, was
a first-class cricketer who played for Northamptonshire for three seasons after the Second World War.
</item 7>

<item 8>
South Channel
South Channel is a small channel in the United States located in Massachusetts Bay near Boston, Massachusetts. It runs alongside Devils Back and Aldridge Ledge
from northeast of Ram Head to the western coast of Commissioners Ledge.
</item 8>

<item 9>
Harmony Point
Harmony Point is a point which lies close west of Harmony Cove and forms the western extremity of Nelson Island, in the South Shetland Islands of Antarctica. It
was charted in 1935 by Discovery Investigations personnel on the "Discovery II", and named from association with Harmony Cove.
</item 9>

<item 10>
Lake Helena
Lake Helena is a body of water along Prickly Pear Creek in the Helena Valley of Lewis and Clark County in southwestern Montana. It is in size and is above sea
level.
</item 10>

<item 11>
Vestal Goodman
Vestal Goodman died at the age 74 of complications from influenza while on Christmas vacation in Florida with her family. She died in the ambulance on the way
to the hospital in Celebration, Florida. Her son Rick said it was very appropriate for her death that it would happen in a place called Celebration.
</item 11>

<item 12>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 12>

<item 13>
Georgian Bay
Georgian Bay (French: Baie Georgienne) is a large bay of Lake Huron, located entirely within Ontario, Canada. The main body of the bay lies east of the Bruce
Peninsula and Manitoulin Island. To its northwest is the North Channel.
</item 13>

<item 14>
Silver Lake (Harrisville, New Hampshire)
Silver Lake is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Harrisville and Nelson. Water from Silver
Lake flows via Minnewawa Brook and The Branch to the Ashuelot River, a tributary of the Connecticut River.
</item 14>

<item 15>
Lansdowne River
Lansdowne River, a watercourse of the Manning River catchment, is located in the Mid North Coast district of New South Wales, Australia.
</item 15>

<item 16>
Lake District
The Lake District is located entirely within the county of Cumbria. All the land in England higher than 3,000 feet (914 m) above sea level lies within the
National Park, including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, Wast Water and
Windermere.
</item 16>

<item 17>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 17>

<item 18>
Territorial waters
Territorial waters or a territorial sea, as defined by the 1982 United Nations Convention on the Law of the Sea, is a belt of coastal waters extending at most
12 nautical miles (22.2 km; 13.8 mi) from the baseline (usually the mean low - water mark) of a coastal state. The territorial sea is regarded as the sovereign
territory of the state, although foreign ships (civilian) are allowed innocent passage through it, or transit passage for straits; this sovereignty also extends
to the airspace over and seabed below. Adjustment of these boundaries is called, in international law, maritime delimitation.
</item 18>

<item 19>
James Hemming
James Hemming died in Kingston Hospital, Kingston upon Thames, leaving an estate worth £1,615,879 net. Beneficiaries from his will included Oxfam, National
Children's Bureau, Amnesty International UK, Friends of the Earth, World Wide Fund for Nature, Greenpeace, Cancer Research Campaign, British Humanist
Association, Arthritis and Rheumatism Council, Unicef, and the Adlerian Society for Individual Psychology.
</item 19>

<item 20>
Lake Manzala
Lake Manzala ( "baḥīrat manzala"), also Manzaleh, is a brackish lake, sometimes called a lagoon, in northeastern Egypt on the Nile Delta near Port Said and a
few miles from the ancient ruins at Tanis. It is the largest of the northern deltaic lakes of Egypt. As of 2008 it is 47 km long and 30 km wide.
</item 20>

<item 21>
Lambly Creek
Lambly Creek is located in the Okanagan region of British Columbia. The creek flows into Okanagan Lake from the west across from Kelowna. Lambly Creek is also
known as Bear Creek. In 1876, gold was discovered in the Creek. The creek was mined for gold. Gold Nuggets with a $5 value have been recovered from the creek.
</item 21>

<item 22>
Bethania, Queensland
Bethania is a suburb of Logan City, Queensland, Australia. It is situated on the main Beenleigh railway line and lies south of the Logan River. The lower lying
areas near the river occasionally suffer floods.
</item 22>

<item 23>
Mono Lake Committee
The Mono Lake Committee (MLC) is an environmental organization based in Lee Vining, California in the United States. Its mission is to preserve Mono Lake, by
reducing diversions of water from the Eastern Sierra watersheds by the Los Angeles Department of Water and Power (LADWP).
</item 23>

<item 24>
Deddick River
The Deddick River is a perennial river of the Snowy River catchment, located in the Alpine region of the Australian state of Victoria.
</item 24>

<item 25>
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 25>

<item 26>
Store Lungegårdsvannet
Store Lungegårdsvannet is a bay located in the city and municipality of Bergen in Hordaland county, Norway. The bay separates the city centre, located in the
borough of Bergenhus, from the southern boroughs of the city, Årstad, Fana, and Ytrebygda. The bay is situated at the end of the Puddefjorden.
</item 26>

<item 27>
Thames Ditton
Thames Ditton is a suburban village by and on the River Thames, in the Elmbridge borough of Surrey, England. Apart from a large inhabited island in the river,
it lies on the southern bank, centred 12.2 miles (19.6 km) southwest of Charing Cross in central London. Thames Ditton is just outside Greater London but within
the Greater London Urban Area as defined by the Office for National Statistics. Its clustered village centre and shopping area on a winding High Street is
surrounded by housing, schools and sports areas. Its riverside faces the Thames Path and Hampton Court Palace Gardens and golf course in the London Borough of
Richmond upon Thames. Its most commercial area is spread throughout its conservation area and contains restaurants, cafés, shops and businesses.
</item 27>

<item 28>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 28>

<item 29>
Bravo Glacier
Bravo Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica extending 2.1 km in northwest-southeast direction and 2.3 km in
southwest-northeast direction and draining the south slopes of Dryanovo Heights to flow southeastwards into Shopski Cove.
</item 29>

<item 30>
McLean Glacier
McLean Glacier () is a tributary glacier located north of Mount Hemphill in the southwest part of the Anare Mountains, Antarctica, draining west and entering
the lower part of Ebbe Glacier just south of Beaman Glacier. It was named by the Advisory Committee on Antarctic Names for Kenneth S. McLean, a topographic
engineer with the United States Geological Survey Topo East–West party that surveyed this area in the 1962–63 season.
</item 30>

<item 31>
Bouvier Beale
Beale was born on February 13, 1922, in New York City, New York. He was the youngest son of Phelan Beale Sr. and his wife Edith Ewing Bouvier Beale (known as
"Big Edie"), daughter of his father's law partner, John Vernou Bouvier Jr. Beale grew up at Grey Gardens at 3 West End Road in the wealthy Georgica Pond
neighborhood in East Hampton on Long Island. Beale was known as "Buddy" to his friends and family. He attended Westminster School in Simsbury, Connecticut.
</item 31>

<item 32>
Teufelsbäder
The Teufelsbäder ("Devil's Baths") is the name of a moor landscape near Osterode am Harz in the Harz Mountains of central Germany. It lies within the nature
reserve of the same name southeast of Augustental on the B 243 federal road.
</item 32>

<item 33>
Kilaben Bay, New South Wales
Kilaben Bay is a suburb of the city of Lake Macquarie in the Hunter Region of New South Wales, Australia. It is named for the bay of the same name that lies to
the south of the suburb. The suburb's western boundary is heavily forested. Kilaben Bay is one of many suburbs that ring Lake Macquarie, Lake Munmorah, and
Tuggerah Lake. Kilaben Bay is part of the West Ward of the City of Lake Macquarie local government area. For telephone call charges, Kilaben Bay is within the
local call zone of the City of Newcastle.
</item 33>

<item 34>
Wollaston Peninsula
The Wollaston Peninsula (previously, Wollaston Land) is a west-pointing peninsula located on southwestern Victoria Island, Canada. It is bordered by Prince
Albert Sound to the north, Amundsen Gulf to the west and Dolphin and Union Strait to the south. Most of the peninsula lies in Nunavut's Kitikmeot Region but a
smaller portion lies within the Northwest Territories's Inuvik Region. The peninsula is long, and between wide. Its westernmost point is Cape Baring.
</item 34>

<item 35>
Lake Urana Nature Reserve
The Lake Urana Nature Reserve is a protected nature reserve situated adjacent to Lake Urana, a salt lake, that is located in the Riverina region of New South
Wales in eastern Australia. The reserve is situated near the rural locality of . The lake is shallow and intermittently filled by flooding that forms in a
natural depression. The lake fills every 10 to 20 years and retains water for several years; with no natural outflow, it is drained via evaporation.
</item 35>

<item 36>
Lake District
It is located entirely within the county of Cumbria, and all the land in England higher than 3,000 feet (910 m) above sea level lies within the National Park,
including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, respectively Wast Water and
Windermere.
</item 36>

<item 37>
Klehini River
The Klehini River is about long from its source in British Columbia to its mouth at the Chilkat River, of which it is the largest tributary. The Klehini River
is renowned for its salmon runs, its biannual congregation of bald eagles—the second largest in the Haines area after the Chilkat River's Council Grounds—and
for the Klehini Falls. The Klehini also delineates the northern boundary of the Chilkat Range.
</item 37>

<item 38>
Partridge Lake (BC-Yukon)
Partridge Lake is a lake in the Yukon and British Columbia, Canada that is part of the Bering Sea drainage basin. The primary inflow, at the south, and outflow,
at the north, is the Partridge River, which flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea. A
secondary inflow, at the southwest, is Jones Creek.
</item 38>

<item 39>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 39>

<item 40>
Leo Wright
Leo Wright (December 14, 1933 in Wichita Falls, Texas – January 4, 1991 in Vienna) was an American jazz musician who played alto saxophone, flute and clarinet.
He played with Charles Mingus, Kenny Burrell, Johnny Coles, Blue Mitchell and Dizzy Gillespie in the late 1950s, early 1960s and in the late 1970s.
</item 40>

<item 41>
Silver Lake (Madison, New Hampshire)
Silver Lake is a water body located in Carroll County in eastern New Hampshire, United States, in the town of Madison. The village of Silver Lake within Madison
lies at the north end of the lake. Water from Silver Lake flows via the West Branch, through the Ossipee Pine Barrens to Ossipee Lake and ultimately to the Saco
River in Maine.
</item 41>

<item 42>
Paul-Louis Halley
The inquest into the death of Paul-Louis Halley took place in Oxford, England, in late October 2005. A jury returned a verdict of accidental death.
</item 42>

<item 43>
Inverleith Harbour
Inverleith Harbour is a small bay between Andrews Point and Briggs Peninsula along the northeast coast of Anvers Island, in the Palmer Archipelago, Antarctica.
It was presumably discovered by whalers working in this area who gave the name "Inverleith" or "Leith Harbour". "Inverleith Harbour" ("inver" meaning the place
of meeting of rivers or where a river falls into the sea or lake) is recommended because the name "Leith Harbour" is used elsewhere in the Antarctic. Leith,
Scotland, is the home of Salvesen and Company, a whaling firm which has operated extensively in Antarctic waters.
</item 43>

<item 44>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 44>

<item 45>
Lost Seal Stream
Lost Seal Stream () is a glacial meltwater stream, long, draining from the west margin of Commonwealth Glacier into the northeast end of Lake Fryxell, in Taylor
Valley, Victoria Land, Antarctica. The name was suggested by Diane McKnight, leader of a United States Geological Survey team that studied the hydrology of
streams flowing into Lake Fryxell in several seasons, 1987–94, and commemorates the encounter with a living Weddell seal. The seal wandered into the area north
of Lake Fryxell during November 1990 and was evacuated by helicopter to New Harbour after it entered the camp area. A mummified seal is prominent at the mouth
of the stream.
</item 45>

<item 46>
Lake Miers
Lake Miers () is a small lake in Miers Valley, Antarctica, lying east of the snouts of Miers Glacier and Adams Glacier, and filled by meltwater from these
glaciers. A stream from the lake flows down the valley in the warmest weather to reach the coast of Victoria Land. The lake was named after Miers Glacier in
1957 by the New Zealand Blue Glacier Party of the Commonwealth Trans-Antarctic Expedition, 1956–58.
</item 46>

<item 47>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 47>

<item 48>
Tatla Lake
Tatla Lake is a freshwater lake in the West Chilcotin area of British Columbia, Canada, situated just east of the community of Tatla Lake, British Columbia.
This long, narrow lake, known for good kokanee fishing, is part of the Fraser River drainage basin.
</item 48>

<item 49>
Lake Jabs
Lake Jabs is a small lake next east of Club Lake in the central part of Breidnes Peninsula, Vestfold Hills, Antarctica. The area was photographed by U.S. Navy
Operation Highjump (1946–47), Australian National Antarctic Research Expeditions (1954–58) and the Soviet Antarctic Expedition (1956). The lake was named by the
Antarctic Names Committee of Australia after B.V. Jabs, a weather observer at nearby Davis Station in 1961.
</item 49>

<item 50>
Hoek Glacier
Hoek Glacier () is a glacier flowing into Dimitrov Cove northeast of Veshka Point on the northwest coast of Velingrad Peninsula on Graham Coast in Graham Land,
Antarctica, southward of the Llanquihue Islands. It was charted by the British Graham Land Expedition under John Rymill, 1934–37, and was named by the UK
Antarctic Place-Names Committee in 1959 for Henry W. Hoek (1878–1951), a pioneer Swiss (formerly German) ski-mountaineer and author of one of the earliest
skiing manuals.
</item 50>
=== END ITEM id=78a5e9b6f6e56963 ===
