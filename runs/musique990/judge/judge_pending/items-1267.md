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

=== ITEM id=92779741206acb7d ===
Gold sentences and facts:
Sentence 0: The 2017 Major League Baseball All - Star Game was the 88th edition of the Major League Baseball All Star Game. The game was hosted by the Miami Marlins and was played at Marlins Park on July 11, 2017. It was televised nationally by Fox. The game was the first since 2002 whose outcome did not determine home - field advantage for the World Series; instead, the team with the better regular - season record will have home - field advantage. The Marlins were announced as the hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred; the game was the Marlins' first time hosting, leaving the Tampa Bay Rays as the only MLB franchise not to have hosted an All - Star game.
  Fact 0.0: The 2017 Major League Baseball All-Star Game was the 88th edition of the Major League Baseball All-Star Game.
  Fact 0.1: The 2017 All-Star Game was hosted by the Miami Marlins.
  Fact 0.2: The 2017 All-Star Game was played at Marlins Park on July 11, 2017.
  Fact 0.3: The 2017 All-Star Game was televised nationally by Fox.
  Fact 0.4: The 2017 All-Star Game was the first since 2002 whose outcome did not determine home-field advantage for the World Series.
  Fact 0.5: Home-field advantage for the World Series instead went to the team with the better regular-season record.
  Fact 0.6: The Marlins were announced as the hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred.
  Fact 0.7: The 2017 All-Star Game was the Marlins' first time hosting.
  Fact 0.8: After the Marlins' hosting, the Tampa Bay Rays were the only MLB franchise not to have hosted an All-Star game.
Sentence 1: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 1.0: MVP voting takes place before the postseason.
  Fact 1.1: MVP results are not announced until after the World Series.
  Fact 1.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 1.3: The BBWAA reduced that number to two per league city in 1961.
  Fact 1.4: The BBWAA does not offer a clear-cut definition of what 'most valuable' means.
  Fact 1.5: The BBWAA leaves the judgment of what 'most valuable' means to the individual voters.
Sentence 2: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 2.0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx.
  Fact 2.1: The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 2.2: The Yankees are one of two major league clubs based in New York City.
  Fact 2.3: The other New York City major league club is the National League's New York Mets.
  Fact 2.4: The club began play in the AL as the Baltimore Orioles, in the season.
  Fact 2.5: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 2.6: Farrell and Devery moved the franchise to New York City.
  Fact 2.7: Farrell and Devery renamed the club the New York Highlanders.
  Fact 2.8: The Highlanders were officially renamed the Yankees.
Sentence 3: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 3.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 3.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 3.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 3.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 3.4: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 3.5: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 18 World Series and won 6.
  Fact 3.6: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.

Retrieved items:
<item 1>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 1>

<item 2>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 2>

<item 3>
Exhibition game
Several MLB teams used to play regular exhibition games during the year against nearby teams in the other major league, but regular-season interleague play has
made such games unnecessary. The two Canadian MLB teams, the Toronto Blue Jays of the American League and the Montreal Expos of the National League, met
annually to play the Pearson Cup exhibition game; this tradition ended when the Expos moved to Washington DC for the 2005 season. Similarly, the New York
Yankees played in the Mayor's Trophy Game against various local rivals from 1946 to 1983.
</item 3>

<item 4>
2017 Major League Baseball All-Star Game
The 2017 Major League Baseball All - Star Game was the 88th edition of the Major League Baseball All Star Game. The game was hosted by the Miami Marlins and was
played at Marlins Park on July 11, 2017. It was televised nationally by Fox. The game was the first since 2002 whose outcome did not determine home - field
advantage for the World Series; instead, the team with the better regular - season record will have home - field advantage. The Marlins were announced as the
hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred; the game was the Marlins' first time hosting, leaving the Tampa Bay Rays as the
only MLB franchise not to have hosted an All - Star game.
</item 4>

<item 5>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 5>

<item 6>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. Dirk Nowitzki and LeBron James both hold the record for most All - Star Game selections among active players, with 13 selections. Bob
Cousy, John Havlicek, and LeBron James are tied for the most consecutive games actually played, appearing in 13 straight All - Star Games. Tim Duncan also
played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named to All - Star Game rosters, but never
actually played in the game due to injury.
</item 6>

<item 7>
Major League Baseball wild card
In Major League Baseball (MLB), the wild - card teams are the two teams in each of the two leagues (American and National) that have qualified for the
postseason despite failing to win their division. Both teams in each league possess the two best winning percentages in their respective league after the three
division winners. The wild card was first instituted in MLB in 1994, with one wild - card team per league advancing to the Division Series in the postseason to
face a division winner. In 2012, the system was modified to add a second wild - card team per league and pit each league's wild - card teams against each other
in a play - in game -- the MLB wild - card game -- the winner of which would then advance to the Division Series and play the team with the best record. This
system ensures that the team with the second - best record in each league, after the three division winners and the team with the first - best record in the
league that is a non-division winner, will also get a postseason berth, even if it is n't a division champion.
</item 7>

<item 8>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 8>

<item 9>
2016 Major League Baseball All-Star Game
The 2016 Major League Baseball All - Star Game was the 87th edition of the Major League Baseball All - Star Game. The game was hosted by the San Diego Padres
and was played at Petco Park on July 12, 2016. It was televised nationally on Fox. The American League All - Stars defeated the National League All - Stars by a
score of 4 -- 2 to win home field advantage for the 2016 World Series (which went to the Cleveland Indians). This was also the last time home - field advantage
for the World Series was determined by the outcome of the All - Star Game.
</item 9>

<item 10>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 10>

<item 11>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 11>

<item 12>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 12>

<item 13>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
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
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 15>

<item 16>
Exhibition game
It also used to be commonplace to have a team play an exhibition against Minor League affiliates during the regular season, but worries of injuries to players,
along with travel issues, have made this very rare. Exhibitions between inter-city teams in different leagues, like Chicago's Crosstown Classic and New York's
Subway Series which used to be played solely as exhibitions for bragging rights are now blended into interleague play. The annual MLB All-Star Game, played in
July between players from AL teams and players from NL teams, was long considered an exhibition match, but as of 2003 this status was questioned because the
league whose team wins the All-Star game has been awarded home field advantage for the upcoming World Series.
</item 16>

<item 17>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 17>

<item 18>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 18>

<item 19>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 19>

<item 20>
Willie Mays
Mays won two National League (NL) Most Valuable Player (MVP) awards, ended his career with 660 home runs - third at the time of his retirement and currently
fifth all - time - and won a record - tying 12 Gold Glove awards beginning in 1957, when the award was introduced.
</item 20>
=== END ITEM id=92779741206acb7d ===
