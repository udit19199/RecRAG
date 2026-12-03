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

=== ITEM id=63bd2d35dbcd6af5 ===
Gold sentences and facts:
Sentence 0: The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
  Fact 0.0: The 2018 Major League Baseball season began on March 29, 2018.
  Fact 0.1: The 2018 Major League Baseball season is scheduled to end on September 30.
  Fact 0.2: The Postseason will begin on October 2.
  Fact 0.3: The 2018 World Series is set to begin on October 23.
  Fact 0.4: A potential Game 7 of the 2018 World Series is scheduled on October 31.
Sentence 1: He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988, playing five games for them in the 1989 season.
  Fact 1.0: Wilson was released by the Indians following the 1986 season.
  Fact 1.1: After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988.
  Fact 1.2: Wilson played five games for the Seattle Mariners in the 1989 season.
Sentence 2: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
  Fact 2.0: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio.
  Fact 2.1: The Cleveland Indians compete in Major League Baseball as a member club of the American League Central division.
  Fact 2.2: The Cleveland Indians have played at Progressive Field since an unspecified date.
  Fact 2.3: The Cleveland Indians' spring training facility is Goodyear Ballpark in Goodyear, Arizona.
  Fact 2.4: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won two World Series championships, in 1920 and 1948.
  Fact 2.5: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won 10 Central Division titles.
  Fact 2.6: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won six American League pennants.
  Fact 2.7: The Cleveland Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.

Retrieved items:
<item 1>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set begin on September 6, 2018 with the NFL Kickoff Game,
likely to be hosted by the defending Super Bowl LII champion. The season will conclude with Super Bowl LIII, the league's championship game, on February 3, 2019
at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 1>

<item 2>
Exhibition game
It also used to be commonplace to have a team play an exhibition against Minor League affiliates during the regular season, but worries of injuries to players,
along with travel issues, have made this very rare. Exhibitions between inter-city teams in different leagues, like Chicago's Crosstown Classic and New York's
Subway Series which used to be played solely as exhibitions for bragging rights are now blended into interleague play. The annual MLB All-Star Game, played in
July between players from AL teams and players from NL teams, was long considered an exhibition match, but as of 2003 this status was questioned because the
league whose team wins the All-Star game has been awarded home field advantage for the upcoming World Series.
</item 2>

<item 3>
Cleveland Indians
The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club
of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in
Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along
with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all
30 current Major League teams.
</item 3>

<item 4>
Exhibition game
The Arena Football League briefly had a two-game exhibition season in the early 2000s, a practice that ended in 2003 with a new television contract. Exhibition
games outside of a structured season are relatively common among indoor American football leagues; because teams switch leagues frequently at that level of
play, it is not uncommon to see some of the smaller leagues schedule exhibition games against teams that are from another league, about to join the league as a
probational franchise, or a semi-pro outdoor team to fill holes in a schedule.
</item 4>

<item 5>
New York Yankees
The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball
(MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City, the other being the New York
Mets of the National League. In the 1901 season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank
Farrell and Bill Devery purchased the franchise (which had ceased operations) and moved it to New York City, renaming the club the New York Highlanders. The
Highlanders were officially renamed the Yankees in 1913.
</item 5>

<item 6>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set to begin on September 6, 2018 with the NFL Kickoff Game
with the defending Super Bowl LII champion Philadelphia Eagles hosting the Atlanta Falcons. The season will conclude with Super Bowl LIII, the league's
championship game, on February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 6>

<item 7>
Oklahoma City
Oklahoma City is the annual host of the Big 12 Baseball Tournament, the World Cup of Softball, and the annual NCAA Women's College World Series. The city has
held the 2005 NCAA Men's Basketball First and Second round and hosted the Big 12 Men's and Women's Basketball Tournaments in 2007 and 2009. The major
universities in the area – University of Oklahoma, Oklahoma City University, and Oklahoma State University – often schedule major basketball games and other
sporting events at Chesapeake Energy Arena and Chickasaw Bricktown Ballpark, although most home games are played at their campus stadiums.
</item 7>

<item 8>
Chicago Cubs
In 1984, each league had two divisions, East and West. The divisional winners met in a best-of-5 series to advance to the World Series, in a "2–3" format, first
two games were played at the home of the team who did not have home field advantage. Then the last three games were played at the home of the team, with home
field advantage. Thus the first two games were played at Wrigley Field and the next three at the home of their opponents, San Diego. A common and unfounded myth
is that since Wrigley Field did not have lights at that time the National League decided to give the home field advantage to the winner of the NL West. In fact,
home field advantage had rotated between the winners of the East and West since 1969 when the league expanded. In even numbered years, the NL West had home
field advantage. In odd numbered years, the NL East had home field advantage. Since the NL East winners had had home field advantage in 1983, the NL West
winners were entitled to it.
</item 8>

<item 9>
2018 NFL season
The 2018 NFL season is the 99th season of the National Football League (NFL). The season began on September 6, 2018 with the NFL Kickoff Game with the defending
Super Bowl LII champion Philadelphia Eagles defeating the Atlanta Falcons 18 -- 12. The season will conclude with Super Bowl LIII, the league's championship
game, on February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 9>

<item 10>
Jim Cornelison
James Cornelison (born June 20, 1964) is a professional singer who sings ``The Star - Spangled Banner ''and`` O Canada'' at the beginning of home games for the
Chicago Blackhawks and he is accompanied by organist Frank Pellico. Cornelison started singing the anthem for the Blackhawks part - time in 1996; he has been
singing the national anthem for the Blackhawks full - time since 2007. He has also performed the anthem before Chicago Bears home games at Soldier Field during
the 2010 - 11 NFL playoffs, as well as the 2011 season opener against the Atlanta Falcons, which fell on the tenth anniversary of the September 11 attacks.
</item 10>

<item 11>
Lowell Palmer
Lowell Raymond Palmer (born August 18, 1947 in Sacramento, California) is a retired American Major League Baseball pitcher. The right-hander was drafted by the
Philadelphia Phillies in the 1st round (6th pick) of the 1966 amateur draft (Secondary Phase). He played for the Phillies (1969–1971), St. Louis Cardinals
(1972), Cleveland Indians (1972), and San Diego Padres (1974). Palmer was called up to the Phillies after posting a 36–17 record in 3 minor league seasons, with
534 strikeouts in 516 innings pitched, and made his major league debut on June 21, 1969.
</item 11>

<item 12>
2016 Chicago Cubs season
They began the season on April 4, 2016 at the Los Angeles Angels and finished the regular season on October 2, 2016 at the Cincinnati Reds. The Cubs finished
with the best record in Major League Baseball and won their first National League Central title since the 2008 season, winning by 171⁄2 games. The team also
reached the 100 - win mark for the first time since 1935 and won 103 total games, the most wins for the franchise since 1910.
</item 12>

<item 13>
2017 American League Championship Series
The Yankees upset the heavily - favored Cleveland Indians 3 -- 2 in the ALDS to advance. This is the Yankees' 16th appearance in the ALCS, and their second as a
Wild Card. Their last ALCS appearance came in the 2012 American League Championship Series where they got swept by the Detroit Tigers. They had won in eleven of
their previous fifteen appearances. This is the sixth straight year in which an AL East team has made it to the ALCS.
</item 13>

<item 14>
Chicago Cubs
Near the end of the first decade of the double-Bills' guidance, the Cubs won the NL pennant in 1929 and then achieved the unusual feat of winning a pennant
every three years, following up the 1929 flag with league titles in 1932, 1935, and 1938. Unfortunately, their success did not extend to the Fall Classic, as
they fell to their AL rivals each time. The '32 series against the Yankees featured Babe Ruth's "called shot" at Wrigley Field in Game 3. There were some
historic moments for the Cubs as well; In 1930, Hack Wilson, one of the top home run hitters in the game, had one of the most impressive seasons in MLB history,
hitting 56 home runs and establishing the current runs-batted-in record of 191. That 1930 club, which boasted six eventual Hall of Famers (Wilson, Gabby
Hartnett, Rogers Hornsby, George "High Pockets" Kelly, Kiki Cuyler and manager Joe McCarthy) established the current team batting average record of .309.
</item 14>

<item 15>
Chicago Cubs
The team played its first games in 1876 as a founding member of the National League (NL), eventually becoming known officially as the Chicago Cubs for the 1903
season. Officially, the Cubs are tied for the distinction of being the oldest currently active U.S. professional sports club, along with the Atlanta Braves,
which also began play in the NL in 1876 as the Boston Red Stockings (Major League Baseball does not officially recognize the National Association of
Professional Base Ball Players as a major league.)
</item 15>

<item 16>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 16>

<item 17>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 17>

<item 18>
Little League World Series
The Little League Baseball World Series is an annual baseball tournament in the eastern United States for children aged 11 to 13 years old. Originally called
the National Little League Tournament, it was later renamed for the World Series in Major League Baseball. The Series was first held 70 years ago in 1947 and is
held every August in South Williamsport, Pennsylvania. (Although the postal address of the organization is in Williamsport, the Series itself is played at
Howard J. Lamade Stadium and Volunteer Stadium at the Little League headquarters complex in South Williamsport.)
</item 18>

<item 19>
2001–02 WCHL season
The 2001-02 West Coast Hockey League season was the seventh season of the West Coast Hockey League, a North American minor professional league. Eight teams
participated in the regular season, and the Fresno Falcons were the league champions.
</item 19>

<item 20>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 20>

<item 21>
Major League Baseball wild card
In Major League Baseball (MLB), the wild - card teams are the two teams in each of the two leagues (American and National) that have qualified for the
postseason despite failing to win their division. Both teams in each league possess the two best winning percentages in their respective league after the three
division winners. The wild card was first instituted in MLB in 1994, with one wild - card team per league advancing to the Division Series in the postseason to
face a division winner. In 2012, the system was modified to add a second wild - card team per league and pit each league's wild - card teams against each other
in a play - in game -- the MLB wild - card game -- the winner of which would then advance to the Division Series and play the team with the best record. This
system ensures that the team with the second - best record in each league, after the three division winners and the team with the first - best record in the
league that is a non-division winner, will also get a postseason berth, even if it is n't a division champion.
</item 21>

<item 22>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 22>

<item 23>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Cleveland Cavaliers Position Small forward League NBA (1984 - 12 - 30) December 30, 1984 (age 33) Akron,
Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron, Ohio)
NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland Cavaliers
2010 -- 2014 Miami Heat 2014 -- present Cleveland Cavaliers Career highlights and awards 3 × NBA champion (2012, 2013, 2016) 3 × NBA Finals MVP (2012, 2013,
2016) 4 × NBA Most Valuable Player (2009, 2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008,
</item 23>

<item 24>
A League of Their Own
When World War II threatens to shut down Major League Baseball, candy magnate and Cubs owner Walter Harvey (Garry Marshall) persuades his fellow owners to
bankroll a women's league. Ira Lowenstein (David Strathairn) is put in charge, and Ernie Capadino (Jon Lovitz) is sent out to recruit players. Capadino attends
an industrial - league softball game in rural Oregon and likes what he sees in Dottie, the catcher for a local dairy's team. Dottie turns down Capadino's offer,
happy with her simple farm life while waiting for her husband Bob (Bill Pullman) to come back from the war. Her sister and teammate, Kit (Lori Petty), however,
is desperate to get away and make something of herself. Capadino is not impressed by Kit's hitting performance, but agrees to take her along if she can change
Dottie's mind. Dottie agrees, but only for her sister's sake.
</item 24>

<item 25>
Tim Costo
Costo was a first round draft pick (8th overall) in the 1990 Amateur Draft. He was drafted by the Cleveland Indians. He had a nine-year minor League career, in
the farm system for the Indians, the Cincinnati Reds, the St. Louis Cardinals, and the Toronto Blue Jays. He lives in Chattanooga, Tennessee where he is the
Head Baseball coach at The McCallie School.
</item 25>

<item 26>
2018 Major League Baseball season
The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World
Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
</item 26>

<item 27>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Los Angeles Lakers Position Small forward / Guard League NBA (1984 - 12 - 30) December 30, 1984 (age 33)
Akron, Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron,
Ohio) NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland
Cavaliers 2010 -- 2014 Miami Heat 2014 -- 2018 Cleveland Cavaliers 2018 -- present Los Angeles Lakers Career highlights and awards 3 × NBA champion (2012, 2013,
2016) 3 × NBA Finals MVP (2012, 2013, 2016) 4 × NBA Most Valuable Player (2009, 2010, 2012,
</item 27>

<item 28>
2017–18 NBA season
The 2017 -- 18 NBA season will be the 72nd season of the National Basketball Association (NBA). The regular season will begin on October 17, 2017, earlier than
previous seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosting a game
against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played
on February 18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14,
2018.
</item 28>

<item 29>
List of Miami Dolphins broadcasters
9 WBGG Jimmy Cefalo or Dick Stockton (week 4) Jim Mandich and Joe Rose 2011 -- 2015 AM 940 WINZ / FM 105.9 WBGG Jimmy Cefalo Bob Griese and Joe Rose Kim
Bokamper and Keith Sims 2016 - Present AM 560 WQAM / FM KISS 99.9 WKIS Jimmy Cefalo Jason Taylor (Preseason) Bob Griese (Regular season) and Joe Rose Kim
Bokamper and Keith Sims
</item 29>

<item 30>
Challenge Cup
Challenge Cup Current season or competition:: 2017 Challenge Cup Sport Rugby league Instituted 1896 Inaugural season 1896 -- 97 Number of teams 100 + Countries
England Wales Scotland France Canada Winners Hull (5th title) (2017) Most titles Wigan (19 titles) Website challenge cup Broadcast partner Sky Sports BBC
Related competition Super League Championship League 1 National Conference League
</item 30>

<item 31>
A League of Their Own
In 1988, Dottie Hinson (Geena Davis) attends the opening of the new All - American Girls Professional Baseball League (AAGPBL) exhibit at the Baseball Hall of
Fame. She sees many of her former teammates and friends, prompting a flashback to 1943.
</item 31>

<item 32>
Tim Scott (baseball)
Drafted by the Los Angeles Dodgers in the 2nd round of the 1984 MLB amateur draft, Scott made his Major League Baseball debut with the San Diego Padres on June
25, 1991. His final game in the major leagues came on July 2, 1997. His first professional season was in 1984, playing for Los Angeles' rookie league Great
Falls Dodgers. He played his last professional season in 2001, playing for the New York Yankees' Triple-A Columbus Clippers.
</item 32>

<item 33>
Boston Red Sox
The Boston Red Sox are an American professional baseball team based in Boston, Massachusetts. The Red Sox compete in Major League Baseball (MLB) as a member
club of the American League (AL) East division. The Red Sox have won eight World Series championships and have played in twelve. Founded in 1901 as one of the
American League's eight charter franchises, the Red Sox 'home ballpark has been Fenway Park since 1912. The ``Red Sox ''name was chosen by the team owner, John
I. Taylor, around 1908, following the lead of previous teams that had been known as the`` Boston Red Stockings'', including the forerunner of the Atlanta
Braves.
</item 33>

<item 34>
Sports in the United States
The most popular team sports in the United States are American football, basketball, baseball / softball, ice hockey, and soccer (association football). All
five of these team sports are popular with fans, are widely watched on television, have a fully professional league, are played by millions of Americans, enjoy
varsity status at many Division I colleges, and are played in high schools throughout the country.
</item 34>

<item 35>
NFL regular season
From 1961 through 1977, the NFL schedule consisted of fourteen regular season games played over fourteen weeks, except in 1966. Opening weekend typically was
the weekend after Labor Day, or rarely two weekends after Labor Day. Teams played six or seven exhibition games. In 1966 (and 1960), the NFL had an odd number
of franchises, so one team was idle each week. In 1978, the league changed the schedule to include sixteen regular season games and four exhibition games. From
1978 through 1989, the sixteen games were played over sixteen weeks.
</item 35>

<item 36>
American football
American football Larry Fitzgerald (in blue) catches a pass while Cortland Finnegan (in red) plays defense at the 2009 Pro Bowl. Highest governing body IFAF
Nicknames Football gridiron First played November 6, 1869 New Brunswick, New Jersey, United States (Princeton vs. Rutgers) Characteristics Contact Full -
contact Team members 11 (both teams may freely substitute players between downs) Type Team sport ball game Equipment Football (leather prolate spheroid)
Football helmet Pads (shoulder and knee) Venue Football field (rectangular: 120 yards long, 53 1 / 3 yards wide) Glossary Glossary of American football Presence
Country or region Worldwide (most prominent in North America, Europe, and Japan) Olympic No (demonstrated at the 1932 Summer Olympics) World Games Yes
(invitational sport at 2005 and 2017 Games).
</item 36>

<item 37>
Instant replay in Major League Baseball
MLB was the last of the four major North American professional sports leagues to implement an instant replay review system. Instant replay review was first
implemented during the 2008 season. Under that system, only the umpire crew chief could initiate a review, and one or more members of the umpiring crew would
review the video at the stadium and render the decision to uphold or overturn the call. Only boundary home run calls could be reviewed, either if the initial
call was a home run but might not have been (e.g., spectator interference or a foul ball near the foul pole) or if the initial call was not a home run but might
have been (e.g., the ball hit an object such as a railing beyond the outfield wall and then bounced back onto the field).
</item 37>

<item 38>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 38>

<item 39>
Cleveland Cavaliers
LeBron James returned to the Cavs in 2014 -- 15 and led the team back to the playoffs for the first time since 2010, where they claimed their second Eastern
Conference championship. The following season, Cleveland again won the Eastern Conference and returned to the NBA Finals, where they won their first NBA
championship and first major sports title in the city since 1964. The 2016 NBA Finals victory over the Golden State Warriors marked the first time in Finals
history a team had come back to win the series after trailing three games to one. Through the 2016 -- 17 season, the Cavs have made 21 playoff appearances, and
won six Central Division titles, four Eastern Conference titles, and one NBA title.
</item 39>

<item 40>
Brandon Phillips
Brandon Phillips Phillips in 2011 Free agent Second baseman Born: (1981 - 06 - 28) June 28, 1981 (age 37) Raleigh, North Carolina Bats: Right Throws: Right MLB
debut September 13, 2002, for the Cleveland Indians MLB statistics (through September 5, 2018) Batting average. 275 Hits 2,029 Home runs 211 Runs batted in 951
Stolen bases 209 Runs 1,004 Teams Cleveland Indians (2002 -- 2005) Cincinnati Reds (2006 -- 2016) Atlanta Braves (2017) Los Angeles Angels (2017) Boston Red Sox
(2018) Career highlights and awards World Series champion (2018) 3 × All - Star (2010, 2011, 2013) 4 × Gold Glove Award (2008, 2010, 2011, 2013) Silver Slugger
Award (2011) Fielding Bible Award (2008) 30 -- 30 club (2007)
</item 40>

<item 41>
Exhibition game
However, from 1971 to 1975, NBA teams played preseason exhibitions against American Basketball Association teams. In the early days of the NBA, league clubs
sometimes challenged the legendary barnstorming Harlem Globetrotters, with mixed success. The NBA has played preseason games in Europe and Asia. In the 2006 and
2007 seasons, the NBA and the primary European club competition, the Euroleague, conducted a preseason tournament featuring two NBA teams and the finalists from
that year's Euroleague.[citation needed] In the 1998-99 and 2011-12 seasons, teams were limited to only two preseason games due to lockouts.
</item 41>

<item 42>
Arena Football League
Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden
in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at
the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by
a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
</item 42>

<item 43>
Al Michaels (American football)
After attending Ohio State University, he joined the Akron Pros of the National Football League, and played a total of 14 games for the team in the 1923 and
1924 seasons, earning first-team All-Pro honors in 1923. In 1925, he played for the Cleveland Bulldogs, appearing in all 14 of the team's contests. The
following year, Michaels joined the Cleveland Panthers of the new American Football League and appeared in all five games the team played before folding.
</item 43>

<item 44>
Cleveland Bulldogs
The Cleveland Bulldogs were a team that played in Cleveland, Ohio in the National Football League. They were originally called the Indians in 1923, not to be
confused with the Cleveland Indians NFL franchise in 1922. However, after team owner Samuel Deutsch purchased the Canton Bulldogs in 1924, he merged the Canton
team with his Indians and renamed his franchise the Cleveland Bulldogs. The Canton Bulldogs remained a part of the team until 1925, when they were sold back to
Canton. The Cleveland Bulldogs played in the NFL until 1928 when they were relocated to Detroit and became the Detroit Wolverines. The team was later
incorporated into the New York Giants in 1929. The Cleveland Bulldogs won the 1924 NFL championship.
</item 44>

<item 45>
Opening Day
Major League Baseball had most of its teams open the 2011 season on a Thursday (March 31) or Friday (April 1) rather than the traditional Monday, in order to
prevent the World Series from extending into November. Similarly, most teams opened the 2012 season on Thursday (April 5) or Friday (April 6). However,
subsequent seasons through 2017 returned to Monday openers for most teams. For the 2018 season, all 30 teams were scheduled to open the season on Thursday,
March 29 (the earliest domestic start for a regular season in MLB history, and the first time since 1968 that all major league teams were scheduled to start the
season on the same day, although two games were subsequently rained out and postponed to Friday, March 30).
</item 45>

<item 46>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 46>

<item 47>
Major League Baseball draft
The first amateur draft was held in 1965. Unlike most sports drafts, the first - year player draft is held mid-season, in June. Another distinguishing feature
of this draft in comparison with those of other North American major professional sports leagues is its sheer size: under the current collective bargaining
agreement the draft lasts 40 rounds, plus compensatory picks. In contrast, the NFL draft lasts for seven rounds (a maximum of 256 selections), the NHL entry
draft lasts seven rounds and roughly 215 picks, and the NBA draft lasts for only two rounds (60 selections).
</item 47>

<item 48>
Washington Nationals
The Washington Nationals are a professional baseball team based in Washington, D.C.. The Nationals compete in Major League Baseball (MLB) as a member club of
the National League (NL) East division. From 2005 to 2007, the team played in RFK Stadium; since 2008 their home stadium has been Nationals Park on South
Capitol Street in Southeast D.C., near the Anacostia River.
</item 48>

<item 49>
Exhibition game
Several MLB teams used to play regular exhibition games during the year against nearby teams in the other major league, but regular-season interleague play has
made such games unnecessary. The two Canadian MLB teams, the Toronto Blue Jays of the American League and the Montreal Expos of the National League, met
annually to play the Pearson Cup exhibition game; this tradition ended when the Expos moved to Washington DC for the 2005 season. Similarly, the New York
Yankees played in the Mayor's Trophy Game against various local rivals from 1946 to 1983.
</item 49>

<item 50>
Jim Ricca
James Emanuel "Big Jim" Ricca (October 8, 1927 – February 11, 2007) was a professional American football defensive tackle and guard for six seasons in the
National Football League for the Washington Redskins, Philadelphia Eagles and Detroit Lions.
</item 50>

<item 51>
Little League Baseball
1971: The aluminum baseball bat is first used. It was partly developed by Little League Baseball. Lloyd McClendon of Gary, Indiana, dominates the Little League
World Series, hitting five home runs in five at - bats. He later played in the Major Leagues and become the first Little League graduate to manage an MLB club
with the Pittsburgh Pirates.
</item 51>

<item 52>
2000–01 WPHL season
The 2000-01 Western Professional Hockey League season was the fifth and final season of the Western Professional Hockey League, a North American minor pro
league. 14 teams participated in the regular season, and the Bossier-Shreveport Mudbugs were the league champions.
</item 52>

<item 53>
New York Yankees
During the off - season, the Yankees retooled their roster with several star free agent acquisitions, including CC Sabathia, Mark Teixeira, and A.J. Burnett. At
the beginning of the 2009 season, the Yankees opened the new Yankee Stadium, located just a block north on River Avenue from their former home. The Yankees set
a major league record by playing error - free ball for 18 consecutive games from May 14 to June 1, 2009. The Yankees finished first in the AL East. In the ALDS
they defeated the Twins in a sweep before moving on to the ALCS where the Yankees defeated Angels in six games. They defeated the defending champions, the
Philadelphia Phillies, in Game 6 of the World Series 7 -- 3, to take the series 4 -- 2, their 27th World Series title.
</item 53>

<item 54>
Bottom of the 9th '99
Baltimore Orioles center fielder Brady Anderson is featured on the cover. "Bottom of the 9th '99" does not have a Major League Baseball license, but it is
endorsed by the Major League Baseball Players Association. This game has the 1998 opening day rosters with over 700 players. This game has six playing modes:
exhibition, season, training, trade, statistics, and scenario mode.
</item 54>

<item 55>
Great American Ball Park
Statistic Player (s) / Team First game vs. Pittsburgh Pirates First hit Ken Griffey Jr. (a double) First home run Reggie Sanders, Pirates First Reds home run
Austin Kearns, later in the same game First ceremonial first pitch George H.W. Bush First at - bat Kenny Lofton (a ground out)
</item 55>

<item 56>
Cleveland Browns
Since resuming operations in 1999, the Browns have struggled to find success. They have had only two winning seasons (in 2002 and 2007), one playoff appearance
(2002), and no playoff wins. The franchise has also been noted for a lack of stability with quarterbacks, having started 28 players in the position since 1999.
Through the end of the 2017 season, the Browns' win -- loss record since returning to the NFL in 1999 is 88 -- 216. In 2017, the Browns became only the second
team in league history to finish a season with an 0 -- 16 record, joining the 2008 Detroit Lions, and after the Buffalo Bills broke their 17 - year playoff
drought in 2017, the Browns now also hold the longest active playoff drought in the NFL, at 15 seasons.
</item 56>

<item 57>
Season structure of the NHL
The season structure of the National Hockey League (NHL) is divided into the regular season and the Stanley Cup playoffs. In the regular season, which generally
runs from early October through early April, teams play 82 games which determine their standings. The three highest - placed teams in each division and two wild
card teams per conference enter the playoff elimination tournament to determine the Stanley Cup champion.
</item 57>

<item 58>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 58>

<item 59>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26, with a tie in - between the 14th and 15th win. The record for the
longest winning streak by an American League team is held by the 2017 Cleveland Indians at 22. The Chicago Cubs franchise has won 21 games twice, once in 1880
when they were the Chicago White Stockings and once in 1935.
</item 59>

<item 60>
Major League Baseball schedule
The Major League Baseball (MLB) season schedule consists of 162 games for each of the 30 teams in the American League (AL) and National League (NL), played over
approximately six months -- a total of 2,430 games, plus the postseason. The regular season runs from late March / early April to late September / early
October, followed by the postseason which can run to early November. The season begins with the official Opening Day, and, as of 2018, runs 261⁄2 weeks through
the last Sunday of September or first Sunday of October. One or more International Opener games may be scheduled outside the United States before the official
Opening Day. It is possible for a given team to play a maximum of 20 games in the postseason in a given year, provided the team is a wild card and advances to
each of the Division Series, Championship Series, and World Series with each series going the distance (5 games in the Division Series, 7 games in the League
Championship Series / World Series).
</item 60>

<item 61>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 61>

<item 62>
Baseball uniform
In 1916, the Cleveland Indians became the first team to add numbers on their uniforms, positioned on the left sleeve of the home uniforms only. (Okkonen, p. 36,
p. 120) In 1929, numbers were first added on the backs of uniforms by the New York Yankees and the Cleveland Indians. By 1932, all major league baseball teams
had numbers on their players' uniforms. The Brooklyn Dodgers, in 1952, became the first baseball team to add numbers to the fronts of their uniforms. In 1960,
the Chicago White Sox were the first team to place players' names on the back of their jerseys, doing so on their road jerseys; within a few years, this
practice became almost universal in MLB, though to this day the Yankees only wear names on their uniforms for Players Weekend, a yearly event where alternate
uniforms with nicknames are used.
</item 62>

<item 63>
MLB The Show 18
MLB The Show 18 is a baseball video game by SIE San Diego Studio and published by Sony Interactive Entertainment, based on Major League Baseball (MLB). It is
the thirteenth entry of the MLB: The Show franchise, and was released worldwide on March 27, 2018, for PlayStation 4. Aaron Judge is featured as the cover star
for the U.S. version, while Marcus Stroman is on the cover of the Canadian version. A limited amount of people were invited to a closed alpha, which began on
December 22, 2017, until December 26, 2017, to test the online servers. Those who pre-ordered the game received access to the game 4 days early, able to pick up
their copy of the game on March 23, 2018.
</item 63>

<item 64>
2017 CFL season
2017 CFL season Regular season Duration June 22, 2017 -- November 4, 2017 Playoffs Start date November 12, 2017 East Champions Toronto Argonauts 2017 - 11 - 19
West Champions Calgary Stampeders 2017 - 11 - 19 105th Grey Cup Date November 26, 2017 Site TD Place Stadium, Ottawa Champions Toronto Argonauts 2016 ← CFL
seasons → 2018
</item 64>

<item 65>
Chicago Cubs
The Chicago Cubs are an American professional baseball team based in Chicago, Illinois. The Cubs compete in Major League Baseball (MLB) as a member club of the
National League (NL) Central division. The team plays its home games at Wrigley Field, located on the city's North Side. The Cubs are one of two major league
teams in Chicago; the other, the Chicago White Sox, is a member of the American League (AL) Central division. The Cubs, first known as the White Stockings, was
a founding member of the NL in 1876, becoming the Chicago Cubs in 1903.
</item 65>

<item 66>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 66>

<item 67>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set to begin on September 6, 2018 with the NFL Kickoff Game, to
be hosted by the defending Super Bowl LII champion Philadelphia Eagles. The season will conclude with Super Bowl LIII, the league's championship game, on
February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 67>

<item 68>
Major League Baseball
Major League Baseball (MLB) is a professional baseball organization, the oldest of the four major professional sports leagues in the United States and Canada. A
total of 30 teams play in the National League (NL) and American League (AL), with 15 teams in each league. The NL and AL operated as separate legal entities
from 1876 and 1901 respectively. After cooperating but remaining legally separate entities since 1903, the leagues merged into a single organization led by the
Commissioner of Baseball in 2000. The organization also oversees Minor League Baseball, which comprises about 240 teams affiliated with the Major League clubs.
With the World Baseball Softball Confederation, MLB manages the international World Baseball Classic tournament.
</item 68>

<item 69>
New York City
New York City is home to the headquarters of the National Football League, Major League Baseball, the National Basketball Association, the National Hockey
League, and Major League Soccer. The New York metropolitan area hosts the most sports teams in these five professional leagues. Participation in professional
sports in the city predates all professional leagues, and the city has been continuously hosting professional sports since the birth of the Brooklyn Dodgers in
1882. The city has played host to over forty major professional teams in the five sports and their respective competing leagues, both current and historic. Four
of the ten most expensive stadiums ever built worldwide (MetLife Stadium, the new Yankee Stadium, Madison Square Garden, and Citi Field) are located in the New
York metropolitan area. Madison Square Garden, its predecessor, as well as the original Yankee Stadium and Ebbets Field, are some of the most famous sporting
venues in the world, the latter two having been commemorated on U.S. postage stamps.
</item 69>

<item 70>
2017 NFL season
The 2017 regular season's 256 games will be played over a 17 - week schedule which began on September 7. Each of the league's 32 teams plays a 16 - game
schedule, with one bye week for each team. The slate also features games on Monday nights. There are games played on Thursday, including the National Football
League Kickoff game in prime time on September 7 and games on Thanksgiving Day. The regular season will conclude with a full slate of 16 games on Sunday,
December 31, all of which will be intra -- division matchups, as it has been since 2010.
</item 70>

<item 71>
Stan Pawloski
Stanley Walter Pawloski (born September 6, 1931 in Wanamie, Pennsylvania) is an American former Major League Baseball second baseman who played in two games for
the Cleveland Indians during the 1955 season. Pawloski threw and batted right-handed, stood tall and weighed .
</item 71>

<item 72>
Opening Day
Opening Day is the day on which professional baseball leagues begin their regular season. For Major League Baseball and most of the minor leagues, this day
typically falls during the first week of April.
</item 72>

<item 73>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 73>

<item 74>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 74>

<item 75>
2005–06 SPHL season
The 2005–06 Southern Professional Hockey League season was the second season of the Southern Professional Hockey League. The regular season began October 21,
2005, and ended April 12, 2006, after a 56-game regular season and a six-team playoff. The Knoxville Ice Bears won their first SPHL championship.
</item 75>

<item 76>
Cleveland Browns
The Cleveland Browns are a professional American football team based in Cleveland, Ohio. The Browns compete in the National Football League (NFL) as a member
club of the American Football Conference (AFC) North division. The Browns play their home games at FirstEnergy Stadium, which opened in 1999, with
administrative offices and training facilities in Berea, Ohio. The Browns' official colors are brown, orange and white. They are unique among the 32 member
franchises of the NFL in that they do not have a logo on their helmets and are the only team named after a specific person, original coach Paul Brown.
</item 76>

<item 77>
Lehigh Valley IronPigs
The Lehigh Valley IronPigs are a professional Minor League Baseball team that plays in the International League. The IronPigs are the Triple-A affiliate of the
Philadelphia Phillies. The team plays their home games at Coca-Cola Park in Allentown, Pennsylvania. Coca-Cola Park, which opened for the start of the IronPigs'
first season in 2008, seats up to 8,100, with a capacity of 10,000, and cost $50.25 million to complete. In 2016, "Forbes" listed the IronPigs as the
fourth-most valuable Minor League Baseball team with a value of $43 million.
</item 77>

<item 78>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 78>

<item 79>
New York Yankees
The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball
(MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National
League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell
and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders
were officially renamed the Yankees in .
</item 79>

<item 80>
The Franchise (TV series)
The Franchise is an American reality-documentary television show that debuted on July 13, 2011, on the Showtime television network. The series follows Major
League Baseball (MLB) teams before and during the baseball season.
</item 80>

<item 81>
Boston Red Sox
The Boston Red Sox are an American professional baseball team based in Boston, Massachusetts. The Red Sox compete in Major League Baseball (MLB) as a member
club of the American League (AL) East division. The Red Sox have won nine World Series championships, tied for the third-most of any MLB team, and they have
played in 13. Their most recent appearance and win was in . In addition, they won the American League pennant, but were not able to defend their 1903 World
Series championship when the New York Giants refused to participate in the 1904 World Series. Founded in as one of the American League's eight charter
franchises, the Red Sox' home ballpark has been Fenway Park since . The "Red Sox" name was chosen by the team owner, John I. Taylor, "circa" 1908, following the
lead of previous teams that had been known as the "Boston Red Stockings", including the forerunner of the Atlanta Braves.
</item 81>

<item 82>
Canadian Football League
The Canadian Football League (CFL; French: Ligue canadienne de football, LCF) is a professional sports league in Canada. The CFL is the highest level of
competition in Canadian football. Its nine teams, which are located in nine separate cities, are divided into two divisions: the East Division, with four teams,
and the West Division with five teams.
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
Chicago Cubs
The Chicago White Stockings, (today's Chicago Cubs), began spring training in Hot Springs, Arkansas in 1886. President Albert Spalding (founder of Spalding
Sporting Goods) and player/manager Cap Anson brought their players to Hot Springs and played at the Hot Springs Baseball Grounds. The concept was for the
players to have training and fitness before the start of the regular season. After the White Stockings had a successful season in 1886, winning the National
League Pennant, other teams began bringing their players to "spring training".  The Chicago Cubs, St. Louis Browns, New York Yankees, St. Louis Cardinals,
Cleveland Spiders, Detroit Tigers, Pittsburgh Pirates, Cincinnati Reds, New York Highlanders, Brooklyn Dodgers and Boston Red Sox were among the early squads to
arrive. Whittington Park (1894) and later Majestic Park (1909) and Fogel Field (1912) were all built in Hot Springs specifically to host Major League teams.
</item 84>

<item 85>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosted a game against the
Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played on February
18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14, 2018.
</item 85>

<item 86>
1999 Major League Baseball draft
Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring,
Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe
Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University
of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern
California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett
Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds
Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor
University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville,
</item 86>

<item 87>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 87>

<item 88>
2018–19 NHL season
The 2018 -- 19 NHL season will be the 102nd season of operation (101st season of play) of the National Hockey League. 31 teams will be competing in an 82 - game
regular season. The regular season is scheduled to begin on October 3, 2018, and will end on April 6, 2019. The 2019 Stanley Cup playoffs will then begin a few
days afterwards, with the Stanley Cup Finals held in early June.
</item 88>

<item 89>
2017 Arena Football League season
The 2017 Arena Football League season is the 30th season in the history of the Arena Football League (AFL). Prior to the start of the season, the league
contracted to five teams. The 14 - game regular season began on April 7, 2017, when the two new teams, the Baltimore Brigade and the Washington Valor, faced off
in the Verizon Center, and ended on August 5, 2017, when the Tampa Bay Storm lost against the Philadelphia Soul.
</item 89>

<item 90>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 90>

<item 91>
Baseball in Japan
The first Japanese professional league was formed in 1936, and by 1950 had grown big enough to divide into two leagues, known as Nippon Professional Baseball
(NPB). (It is called Puro Yakyū (プロ野球), which simply is a translation of professional baseball.) The Central League included the established teams, and the
Pacific League was made up of new teams and players. The Pacific League uses the designated hitter style of play. The pro baseball season is eight months long
with games beginning in April. Teams play 144 games (as compared to the 162 games of the American major league teams), followed by a playoff system, culminating
in a championship held in October, known as the Japan Series.
</item 91>

<item 92>
1942–43 AHL season
The 1942–43 AHL season was the seventh season of the American Hockey League. Seven teams played 56 games each in the schedule, while an eighth team, the New
Haven Eagles ceased operations 32 games into the season, in January 1943. The Buffalo Bisons won the F. G. "Teddy" Oke Trophy as the Western Division champions,
and their first Calder Cup as league champions.
</item 92>

<item 93>
Sports in the United States
Sports in the United States are an important part of American culture. Based on revenue, the four major professional sports leagues in the United States are
Major League Baseball (MLB), the National Basketball Association (NBA), the National Football League (NFL), and the National Hockey League (NHL). The market for
professional sports in the United States is roughly $69 billion, roughly 50% larger than that of all of Europe, the Middle East, and Africa combined. Major
League Soccer (MLS) is sometimes included in a ``top five ''of leagues of the country. All four enjoy wide - ranging domestic media coverage and are considered
the preeminent leagues in their respective sports in the world, although American football does not have a substantial following in other nations. Three of
those leagues have teams that represent Canadian cities, and all four are the most financially lucrative sports leagues of their sport. American football is the
most popular sport in the United States followed by basketball, baseball, and soccer. Tennis, golf, wrestling, auto racing, arena football, field lacrosse, box
lacrosse and volleyball are also popular sports in the country.
</item 93>

<item 94>
Johnson Fry
Johnson Fry (November 21, 1901 – April 7, 1959), nicknamed "Jay", was a Major League Baseball pitcher who played with the Cleveland Indians for one season. He
pitched in one game during the 1923 Cleveland Indians season on August 24, 1923. A single in his only at-bat left him with a rare MLB career batting average of
1.000.
</item 94>

<item 95>
Winning streak
The longest winning streak in Major League Baseball that does not include a tie is 22 games, achieved by the Cleveland Indians in 2017, which is also the
longest winning streak in the American League. The National League record for consecutive wins without a tie is 21 games, by the 1935 Chicago Cubs.
</item 95>

<item 96>
1998 Milwaukee Brewers season
The Milwaukee Brewers' 1998 season was the first season for the franchise as a member of the National League. The Brewers finished in fifth in the NL Central,
28 games behind the Houston Astros, with a record of 74 wins and 88 losses. Before the 1998 regular season began, two new teams -- the Arizona Diamondbacks and
Tampa Bay Devil Rays -- were added by Major League Baseball. This resulted in the American League and National League having fifteen teams. However, in order
for MLB officials to continue primarily intraleague play, both leagues would need to carry a number of teams that was divisible by two, so the decision was made
to move one club from the AL Central to the NL Central.
</item 96>

<item 97>
New Haven, Connecticut
New Haven has a history of professional sports franchises dating back to the 19th century and has been the home to professional baseball, basketball, football,
hockey, and soccer teams—including the New York Giants of the National Football League from 1973 to 1974, who played at the Yale Bowl. Throughout the second
half of the 20th century, New Haven consistently had minor league hockey and baseball teams, which played at the New Haven Arena (built in 1926, demolished in
1972), New Haven Coliseum (1972–2002), and Yale Field (1928–present).
</item 97>

<item 98>
Houston Astros
The Astros clinched their first division title as a member of the American League West division, and first division title overall since 2001. They also became
the first team in Major League history to win three different divisions, the National League West in 1980 and 1986, the National League Central from 1997 --
1999 and 2001, and now the American League West in 2017. On September 29, the Astros won their 100th game of the season, the second time the Astros finished a
season with over 100 wins (the other time was in 1998). They finished 101 -- 61 (with a 21 - game lead in the division), and faced the Red Sox in the second
round of the AL playoffs. The Astros defeated the Red Sox three games to one, and advanced to the American League Championship Series against the New York
Yankees. The Astros won the ALCS four games to three, and advanced to the World Series to play against the Los Angeles Dodgers. The Astros defeated the Dodgers
in the deciding seventh game of the World Series, winning the first championship in franchise history.
</item 98>

<item 99>
Lee Smith (baseball)
A native of Jamestown in Bienville Parish in north Louisiana, Smith was scouted by Buck O'Neil and drafted by the Cubs in the 1975 MLB Draft. Smith was an
intimidating figure on the pitcher's mound at 6 feet, 6 inches (1.98 m) and 265 pounds (120 kg) with a 95-mile per hour (150 km/h) fastball. In , Smith set a
National League (NL) record with 47 saves for the St. Louis Cardinals, and was runner-up for the league's Cy Young Award; it was the second of three times he
led the NL in saves, and he later led the American League (AL) once while with the Baltimore Orioles in . He also set the major league career record for games
finished (802), and his 1,022 career games pitched were the third-most in history when he retired; he still holds the team records for career saves for the Cubs
(180), and he also held the Cardinals record (160) until 2006.
</item 99>

<item 100>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 100>
=== END ITEM id=63bd2d35dbcd6af5 ===
