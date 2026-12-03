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

=== ITEM id=3f0edaa2634a82aa ===
Gold sentences and facts:
Sentence 0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 0.0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx.
  Fact 0.1: The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 0.2: The Yankees are one of two major league clubs based in New York City.
  Fact 0.3: The other major league club based in New York City is the National League's New York Mets.
  Fact 0.4: In its early season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles).
  Fact 0.5: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 0.6: Frank Farrell and Bill Devery moved the franchise to New York City and renamed the club the New York Highlanders.
  Fact 0.7: The Highlanders were officially renamed the Yankees.
Sentence 1: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 1.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 1.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 1.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 1.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 1.4: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 1.5: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 19 World Series and won 6.
  Fact 1.6: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.
Sentence 2: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 2.0: MVP voting takes place before the postseason.
  Fact 2.1: The MVP results are not announced until after the World Series.
  Fact 2.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 2.3: The BBWAA reduced that number to two per league city in 1961.
  Fact 2.4: The BBWAA does not offer a clear-cut definition of what most valuable means.
  Fact 2.5: The BBWAA leaves the judgment of most valuable to the individual voters.
Sentence 3: Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring, Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville, Massachusetts) 18 Richard Stahl Baltimore Orioles Newton County HS (Covington, Georgia) 19 Alex Ríos Toronto Blue Jays OF San Pedro Martin HS (Guaynabo, PR) 20 Vince Faison San Diego Padres OF Toombs County HS (Lyons, Georgia) 21 Larry Bigbie Baltimore Orioles OF Ball State University 22 Matt Ginter Chicago White Sox Mississippi State University 23 Keith Reed Baltimore Orioles OF Providence College 24 Kurt Ainsworth San Francisco Giants Louisiana State University 25 Mike MacDougal Kansas City Royals Wake Forest University 26 Ben Christensen Chicago Cubs Wichita State University 27 David Walling New York Yankees University of Arkansas 28 Gerik Baxter San Diego Padres Edmonds Woodway HS (Edmonds, Washington) 29 Omar Ortíz San Diego Padres University of Texas - Pan American 30 Chance Caple St. Louis Cardinals Texas A&M University
  Fact 3.0: Josh Hamilton, OF, was picked by the Tampa Bay Devil Rays from Athens Drive HS (Raleigh, North Carolina).
  Fact 3.1: Josh Beckett was picked by the Florida Marlins from Spring HS (Spring, Texas).
  Fact 3.2: Eric Munson was picked by the Detroit Tigers from the University of Southern California.
  Fact 3.3: Corey Myers, SS, was picked by the Arizona Diamondbacks from Desert Vista HS (Phoenix, Arizona).
  Fact 3.4: Pick 5: B.J. Garbe, OF and P, was picked by the Minnesota Twins from Moses Lake HS (Moses Lake, Washington).
  Fact 3.5: Pick 6: Josh Girdley was picked by the Montreal Expos from Jasper HS (Jasper, Texas).
  Fact 3.6: Pick 7: Kyle Snyder was picked by the Kansas City Royals from the University of North Carolina.
  Fact 3.7: Pick 8: Bobby Bradley was picked by the Pittsburgh Pirates from Wellington Community HS (Wellington, Florida).
  Fact 3.8: Pick 9: Barry Zito was picked by the Oakland Athletics from the University of Southern California.
  Fact 3.9: Pick 10: Ben Sheets was picked by the Milwaukee Brewers from Northeast Louisiana University.
  Fact 3.10: Pick 11: Ryan Christianson was picked by the Seattle Mariners from Arlington HS (Riverside, California).
  Fact 3.11: Pick 12: Brett Myers was picked by the Philadelphia Phillies from Englewood Senior HS (Jacksonville, Florida).
  Fact 3.12: Pick 13: Mike Paradis was picked by the Baltimore Orioles from Clemson University.
  Fact 3.13: Pick 14: Ty Howington was picked by the Cincinnati Reds from Hudson's Bay HS (Vancouver, Washington).
  Fact 3.14: Pick 15: Jason Stumm was picked by the Chicago White Sox from Centralia HS (Centralia, Washington).
  Fact 3.15: Pick 16: Jason Jennings was picked by the Colorado Rockies from Baylor University.
  Fact 3.16: Pick 17: Rick Asadoorian, OF, was picked by the Boston Red Sox from Northbridge HS (Whitinsville, Massachusetts).
  Fact 3.17: Pick 18: Richard Stahl was picked by the Baltimore Orioles from Newton County HS (Covington, Georgia).
  Fact 3.18: Pick 19: Alex Rios, OF, was picked by the Toronto Blue Jays from San Pedro Martin HS (Guaynabo, PR).
  Fact 3.19: Pick 20: Vince Faison, OF, was picked by the San Diego Padres from Toombs County HS (Lyons, Georgia).
  Fact 3.20: Pick 21: Larry Bigbie, OF, was picked by the Baltimore Orioles from Ball State University.
  Fact 3.21: Pick 22: Matt Ginter was picked by the Chicago White Sox from Mississippi State University.
  Fact 3.22: Pick 23: Keith Reed, OF, was picked by the Baltimore Orioles from Providence College.
  Fact 3.23: Pick 24: Kurt Ainsworth was picked by the San Francisco Giants from Louisiana State University.
  Fact 3.24: Pick 25: Mike MacDougal was picked by the Kansas City Royals from Wake Forest University.
  Fact 3.25: Pick 26: Ben Christensen was picked by the Chicago Cubs from Wichita State University.
  Fact 3.26: Pick 27: David Walling was picked by the New York Yankees from the University of Arkansas.
  Fact 3.27: Pick 28: Gerik Baxter was picked by the San Diego Padres from Edmonds Woodway HS (Edmonds, Washington).
  Fact 3.28: Pick 29: Omar Ortiz was picked by the San Diego Padres from the University of Texas - Pan American.
  Fact 3.29: Pick 30: Chance Caple was picked by the St. Louis Cardinals from Texas A&M University.

Retrieved items:
<item 1>
Jon Gray
Jonathan Charles Gray (born November 5, 1991) is an American professional baseball pitcher for the Colorado Rockies of Major League Baseball (MLB). The Rockies
chose Gray with the third pick in the 2013 MLB draft, and he made his MLB debut in 2015. Gray previously attended Eastern Oklahoma State College and the
University of Oklahoma, where he played college baseball.
</item 1>

<item 2>
Josh Anderson (baseball)
Joshua Aaron Anderson (born August 10, 1982) is an American retired Major League Baseball (MLB) outfielder. He played college baseball at Eastern Kentucky
University and was drafted in the 4th round of the 2003 Major League Baseball Draft by the Houston Astros.
</item 2>

<item 3>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 3>

<item 4>
Tim Costo
Costo was a first round draft pick (8th overall) in the 1990 Amateur Draft. He was drafted by the Cleveland Indians. He had a nine-year minor League career, in
the farm system for the Indians, the Cincinnati Reds, the St. Louis Cardinals, and the Toronto Blue Jays. He lives in Chattanooga, Tennessee where he is the
Head Baseball coach at The McCallie School.
</item 4>

<item 5>
Houston Astros
The Astros clinched their first division title as a member of the American League West division, and first division title overall since 2001. They also became
the first team in Major League history to win three different divisions, the National League West in 1980 and 1986, the National League Central from 1997 --
1999 and 2001, and now the American League West in 2017. On September 29, the Astros won their 100th game of the season, the second time the Astros finished a
season with over 100 wins (the other time was in 1998). They finished 101 -- 61 (with a 21 - game lead in the division), and faced the Red Sox in the second
round of the AL playoffs. The Astros defeated the Red Sox three games to one, and advanced to the American League Championship Series against the New York
Yankees. The Astros won the ALCS four games to three, and advanced to the World Series to play against the Los Angeles Dodgers. The Astros defeated the Dodgers
in the deciding seventh game of the World Series, winning the first championship in franchise history.
</item 5>

<item 6>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 6>

<item 7>
Little League Baseball
1971: The aluminum baseball bat is first used. It was partly developed by Little League Baseball. Lloyd McClendon of Gary, Indiana, dominates the Little League
World Series, hitting five home runs in five at - bats. He later played in the Major Leagues and become the first Little League graduate to manage an MLB club
with the Pittsburgh Pirates.
</item 7>

<item 8>
1999 Major League Baseball draft
Massachusetts) 18 Richard Stahl Baltimore Orioles Newton County HS (Covington, Georgia) 19 Alex Ríos Toronto Blue Jays OF San Pedro Martin HS (Guaynabo, PR) 20
Vince Faison San Diego Padres OF Toombs County HS (Lyons, Georgia) 21 Larry Bigbie Baltimore Orioles OF Ball State University 22 Matt Ginter Chicago White Sox
Mississippi State University 23 Keith Reed Baltimore Orioles OF Providence College 24 Kurt Ainsworth San Francisco Giants Louisiana State University 25 Mike
MacDougal Kansas City Royals Wake Forest University 26 Ben Christensen Chicago Cubs Wichita State University 27 David Walling New York Yankees University of
Arkansas 28 Gerik Baxter San Diego Padres Edmonds Woodway HS (Edmonds, Washington) 29 Omar Ortíz San Diego Padres University of Texas - Pan American 30 Chance
Caple St. Louis Cardinals Texas A&M University
</item 8>

<item 9>
Mike Trout
He started his professional career in 2009 playing for the Arizona Angels of the rookie - level Arizona League, hitting. 360 with a. 418 OBP and. 506 SLG with
one home run, 25 runs batted in (RBIs), and 13 stolen bases in 187 plate appearances over 39 games. He was beaten out in being named AZL Most Valuable Player by
Cody Decker. He finished the season playing for the Cedar Rapids Kernels of the Class A Midwest League, hitting. 267 over 20 plate appearances in five games.
</item 9>

<item 10>
Ben Roethlisberger
Roethlisberger earned the AP NFL Offensive Rookie of the Year Award in 2004 and his first Pro Bowl selection in 2007. He became the youngest Super Bowl -
winning quarterback in NFL history, leading the Steelers, in only his second professional season, to a 21 -- 10 victory over the Seattle Seahawks in Super Bowl
XL at the age of 23. Roethlisberger led the Steelers to a second Super Bowl title in four seasons as they defeated the Arizona Cardinals in Super Bowl XLIII, 27
-- 23, after completing a game - winning touchdown pass to Santonio Holmes with 35 seconds left in the game. He appeared in his third Super Bowl in Super Bowl
XLV, but the team would fall by a score of 31 - 25 to the Green Bay Packers.
</item 10>

<item 11>
Aaron Edwards
On 25 November 2006 the North Melbourne Football Club selected Aaron Edwards in the 2006 AFL Draft with their sixth round selection (82nd overall pick)
effectively giving Edwards a second chance at elite level.
</item 11>

<item 12>
Major League Baseball draft
While many NHL, NBA, and NFL draftees will eventually reach their respective leagues, the vast majority of players selected in the first - year player draft
will never play in a single MLB game, including many first - rounders. For example, only 31 of 52 first - round draft picks in the 1997 draft eventually made a
big - league appearance, and only 13 of those 31 appeared in more than 100 games as of 2009. In 1997's sixth round, only five of the 30 players selected
eventually made a big league appearance, and only two of those five (Tim Hudson and Matt Wise) played more than 40 innings in the majors. Further illustrating
the unpredictability of the draft's middle and later rounds, none of the 30 players selected in the 18th round ever reached the major leagues, but the 19th
round eventually produced an all - star and World Series MVP, David Eckstein.
</item 12>

<item 13>
List of Major League Baseball single-game grand slam leaders
Every team which had a player hit two grand slams won their milestone games. These games have resulted in other single - game MLB records being set due to the
extreme offensive performance. Lazzeri, for example, proceeded to hit a third home run in the game and finished with a total of eleven runs batted in, an
American League record. Fernando Tatís became the only player to hit two grand slams in the same inning, when he attained the milestone, slugging two in the
third inning for the St. Louis Cardinals on April 23, 1999. In achieving the feat, he also set a new major league record with eight runs batted in a single
inning.
</item 13>

<item 14>
Hart Memorial Trophy
Wayne Gretzky won the award a record nine times during his career, eight consecutively. He has been named MVP more times than any other player in the history of
the other three North American major professional leagues (Major League Baseball (MLB), National Basketball Association, and National Football League). Barry
Bonds is second, having won the MVP award seven times in the MLB. Gretzky and his Edmonton Oilers teammate Mark Messier are the only players to win the Hart
Trophy with more than one team.
</item 14>

<item 15>
Tim Scott (baseball)
Drafted by the Los Angeles Dodgers in the 2nd round of the 1984 MLB amateur draft, Scott made his Major League Baseball debut with the San Diego Padres on June
25, 1991. His final game in the major leagues came on July 2, 1997. His first professional season was in 1984, playing for Los Angeles' rookie league Great
Falls Dodgers. He played his last professional season in 2001, playing for the New York Yankees' Triple-A Columbus Clippers.
</item 15>

<item 16>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 16>

<item 17>
Melvin Mercedes
Melvin Mercedes (born November 2, 1990) is a Dominican former professional baseball pitcher who played in Major League Baseball (MLB) in one game for the
Detroit Tigers on August 15, 2014.
</item 17>

<item 18>
Instant replay in Major League Baseball
MLB was the last of the four major North American professional sports leagues to implement an instant replay review system. Instant replay review was first
implemented during the 2008 season. Under that system, only the umpire crew chief could initiate a review, and one or more members of the umpiring crew would
review the video at the stadium and render the decision to uphold or overturn the call. Only boundary home run calls could be reviewed, either if the initial
call was a home run but might not have been (e.g., spectator interference or a foul ball near the foul pole) or if the initial call was not a home run but might
have been (e.g., the ball hit an object such as a railing beyond the outfield wall and then bounced back onto the field).
</item 18>

<item 19>
Chicago Cubs
Near the end of the first decade of the double-Bills' guidance, the Cubs won the NL pennant in 1929 and then achieved the unusual feat of winning a pennant
every three years, following up the 1929 flag with league titles in 1932, 1935, and 1938. Unfortunately, their success did not extend to the Fall Classic, as
they fell to their AL rivals each time. The '32 series against the Yankees featured Babe Ruth's "called shot" at Wrigley Field in Game 3. There were some
historic moments for the Cubs as well; In 1930, Hack Wilson, one of the top home run hitters in the game, had one of the most impressive seasons in MLB history,
hitting 56 home runs and establishing the current runs-batted-in record of 191. That 1930 club, which boasted six eventual Hall of Famers (Wilson, Gabby
Hartnett, Rogers Hornsby, George "High Pockets" Kelly, Kiki Cuyler and manager Joe McCarthy) established the current team batting average record of .309.
</item 19>

<item 20>
1999 Major League Baseball draft
Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring,
Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe
Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University
of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern
California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett
Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds
Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor
University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville,
</item 20>

<item 21>
2003 World Series
The 2003 World Series was the championship series of Major League Baseball's (MLB) 2003 season. The 99th edition of the World Series, it was a best - of - seven
playoff between the National League (NL) champion Florida Marlins and the American League (AL) champion New York Yankees; the Marlins defeated the heavily
favored Yankees, four games to two. The series was played from October 18 -- 25, 2003. This is the most recent Series in which the losing team outscored the
winning team; the Yankees lost, despite outscoring the Marlins 21 -- 17 in the Series. This was the Marlins' second World Series championship win, having won
their first in 1997. As of 2017, this is the Marlins' last appearance not only in the World Series, but in the postseason at all.
</item 21>

<item 22>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 22>

<item 23>
Jackie Robinson
Robinson had an exceptional 10 - year MLB career. He was the recipient of the inaugural MLB Rookie of the Year Award in 1947, was an All - Star for six
consecutive seasons from 1949 through 1954, and won the National League Most Valuable Player Award in 1949 -- the first black player so honored. Robinson played
in six World Series and contributed to the Dodgers' 1955 World Series championship.
</item 23>

<item 24>
Tony Peña
Tony Peña Peña in 2012 Catcher / Manager Born: (1957 - 06 - 04) June 4, 1957 (age 61) Monte Cristi, Dominican Republic Batted: Right Threw: Right MLB debut
September 1, 1980, for the Pittsburgh Pirates Last MLB appearance September 28, 1997, for the Houston Astros MLB statistics Batting average. 260 Home runs 107
Runs batted in 708 Managerial record 198 -- 285 Winning%. 410 Teams As player Pittsburgh Pirates (1980 -- 1986) St.
</item 24>

<item 25>
Zack Wheeler
Zachary Harrison Wheeler (born May 30, 1990) is an American professional baseball pitcher for the New York Mets of Major League Baseball (MLB). He was drafted
by the San Francisco Giants with the sixth overall pick in the 2009 MLB Draft. Wheeler was then traded to the Mets in 2011, and made his major league debut with
the team in 2013. Prior to being drafted he attended East Paulding High School in Dallas, Georgia.
</item 25>

<item 26>
New York Yankees
The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball
(MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National
League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell
and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders
were officially renamed the Yankees in .
</item 26>

<item 27>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 27>

<item 28>
Chicago Cubs
In 1984, each league had two divisions, East and West. The divisional winners met in a best-of-5 series to advance to the World Series, in a "2–3" format, first
two games were played at the home of the team who did not have home field advantage. Then the last three games were played at the home of the team, with home
field advantage. Thus the first two games were played at Wrigley Field and the next three at the home of their opponents, San Diego. A common and unfounded myth
is that since Wrigley Field did not have lights at that time the National League decided to give the home field advantage to the winner of the NL West. In fact,
home field advantage had rotated between the winners of the East and West since 1969 when the league expanded. In even numbered years, the NL West had home
field advantage. In odd numbered years, the NL East had home field advantage. Since the NL East winners had had home field advantage in 1983, the NL West
winners were entitled to it.
</item 28>

<item 29>
Fernando Tatís
Tatís had the best season of his career in 1999 with the St. Louis Cardinals. He hit 34 home runs with 107 RBIs and 21 stolen bases, with a. 298 batting
average. On April 23, 1999, Tatís made baseball history when he hit two grand slams in one inning. As of 2017, he is still the only batter in MLB history to
accomplish this. Tatís hit both of his grand slams against the pitcher Chan Ho Park of the Los Angeles Dodgers. With his home run feat, Tatís also set a Major
League record with eight runs batted in during a single inning.
</item 29>

<item 30>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 30>

<item 31>
Derek Jeter
Derek Jeter Jeter as a player in 2008 at Camden Yards Shortstop Born: (1974 - 06 - 26) June 26, 1974 (age 43) Pequannock Township, New Jersey Batted: Right
Threw: Right MLB debut May 29, 1995, for the New York Yankees Last MLB appearance September 28, 2014, for the New York Yankees MLB statistics Batting average.
</item 31>

<item 32>
List of Major League Baseball career on-base percentage leaders
Barry Bonds led the National League (NL) in ten seasons, a NL record. Williams also posted the then - highest single - season on - base percentage of. 5528 in
1941, a record that stood for 61 years until Bonds broke it with a. 5817 OBP in 2002. Bonds broke his own record in 2004, setting the current single - season
mark of. 6094.
</item 32>

<item 33>
Tom Brady
Over his career, Brady has won two league MVP awards, five Super Bowls, and four Super Bowl MVP Awards. A 12 - time Pro Bowler, Brady has also twice led the NFL
in passing yardage. As of November 2017, he currently owns the third - highest career passer rating (97.9) among quarterbacks with at least 1,500 career passing
attempts. He has thrown for more passing yards and touchdowns than any quarterback in NFL postseason history; he also has won more playoff games than any other
quarterback. As a result of his highly successful career, Brady is rated among the greatest quarterbacks of all time.
</item 33>

<item 34>
Aroldis Chapman
Aroldis Chapman Chapman pitching for the New York Yankees in 2016 New York Yankees -- No. 54 Relief pitcher Born: (1988 - 02 - 28) February 28, 1988 (age 30)
Holguín Province, Cuba Bats: Left Throws: Left MLB debut August 31, 2010, for the Cincinnati Reds MLB statistics (through August 14, 2018) Win -- loss record 30
-- 24 Earned run average 2.20 Strikeouts 789 Saves 235 WHIP 1.01 Teams Cincinnati Reds (2010 -- 2015) New York Yankees (2016) Chicago Cubs (2016) New York
Yankees (2017 -- present) Career highlights and awards 5 × All - Star (2012 -- 2015, 2018) World Series champion (2016) MLB records Fastest pitch in MLB history
-- 105.1 miles per hour (169.1 km / h) Fastest MLB pitcher to reach 500 strikeouts Medals (hide) Men's Baseball Representing Cuba Pan American Games 2007 Rio de
Janeiro Team Baseball World Cup 2007 Taipei Team
</item 34>

<item 35>
Lee Smith (baseball)
A native of Jamestown in Bienville Parish in north Louisiana, Smith was scouted by Buck O'Neil and drafted by the Cubs in the 1975 MLB Draft. Smith was an
intimidating figure on the pitcher's mound at 6 feet, 6 inches (1.98 m) and 265 pounds (120 kg) with a 95-mile per hour (150 km/h) fastball. In , Smith set a
National League (NL) record with 47 saves for the St. Louis Cardinals, and was runner-up for the league's Cy Young Award; it was the second of three times he
led the NL in saves, and he later led the American League (AL) once while with the Baltimore Orioles in . He also set the major league career record for games
finished (802), and his 1,022 career games pitched were the third-most in history when he retired; he still holds the team records for career saves for the Cubs
(180), and he also held the Cardinals record (160) until 2006.
</item 35>

<item 36>
Yao Ming
Yao was pressured to enter the NBA draft in 1999 by Li Yaomin, the deputy general manager of the Shanghai Sharks. Li also influenced Yao to sign a contract for
Evergreen Sports Inc. to serve as his agent. The agreement entitled Evergreen to 33% of Yao's earnings, but the contract was later determined to be invalid.When
Yao decided to enter the 2002 NBA draft, a group of advisers was formed that came to be known as "Team Yao". The team consisted of Yao's negotiator, Erik Zhang;
his NBA agent, Bill Duffy; his Chinese agent, Lu Hao; University of Chicago economics professor John Huizinga; and the vice president for marketing at BDA
Sports Management, Bill Sanders. Yao was widely predicted to be picked number one overall. However, some teams were concerned about Yao's NBA eligibility
because of uncertainty over whether the CBA would let Yao play in the United States.Shortly after Wang Zhizhi refused to return to China to play for the
national team and was subsequently banned from playing for China, the CBA stipulated that Yao would have to return to play for the national team.
</item 36>

<item 37>
Tom Brady
Brady has been honored with four Super Bowl MVP awards (Super Bowl XXXVI, XXXVIII, XLIX, and LI), the most ever by a single player, has won two league MVP
awards (2007 and 2010), has been selected to 12 Pro Bowls, and has led his team to more division titles (14) than any other quarterback in NFL history. As of
the end of the 2016 season, Brady is fourth all - time in career passing yards, fourth in career touchdown passes, and third in career passer rating. His career
postseason record is 25 -- 9, winning more playoff games than any other quarterback, and he has appeared in more playoff games than any player at any position.
Brady has never had a losing season as a starting quarterback in the NFL. His combined regular - season and postseason wins are also the most of any quarterback
in NFL history. Because of his accomplishments and accolades, many analysts and sportswriters consider Brady to be among the greatest quarterbacks of all time.
Due to his late draft selection, Brady is considered to be the biggest ``steal ''in the history of the NFL Draft.
</item 37>

<item 38>
Chicago Cubs
In June, 1998 Sammy Sosa exploded into the pursuit of Roger Maris' home run record. Sosa had 13 home runs entering the month, representing less than half of
Mark McGwire's total. Sosa had his first of four multi-home run games that month on June 1, and went on to break Rudy York's record with 20 home runs in the
month, a record that still stands. By the end of his historic month, the outfielder's 33 home runs tied him with Ken Griffey, Jr. and left him only four behind
McGwire's 37. Sosa finished with 66 and won the NL MVP Award.
</item 38>

<item 39>
MLB The Show 18
MLB The Show 18 is a baseball video game by SIE San Diego Studio and published by Sony Interactive Entertainment, based on Major League Baseball (MLB). It is
the thirteenth entry of the MLB: The Show franchise, and was released worldwide on March 27, 2018, for PlayStation 4. Aaron Judge is featured as the cover star
for the U.S. version, while Marcus Stroman is on the cover of the Canadian version. A limited amount of people were invited to a closed alpha, which began on
December 22, 2017, until December 26, 2017, to test the online servers. Those who pre-ordered the game received access to the game 4 days early, able to pick up
their copy of the game on March 23, 2018.
</item 39>

<item 40>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 40>

<item 41>
Jacoby Ellsbury
Jacoby Ellsbury Ellsbury with the Yankees in 2014 New York Yankees -- No. 22 Center fielder Born: (1983 - 09 - 11) September 11, 1983 (age 34) Madras, Oregon
Bats: Left Throws: Left MLB debut June 30, 2007, for the Boston Red Sox MLB statistics (through 2017 season) Batting average. 284 Home runs 104 Runs batted in
512 Stolen bases 343 Teams Boston Red Sox (2007 -- 2013) New York Yankees (2014 -- 2017) Career highlights and awards 2 × World Series champion (2007, 2013) All
- Star (2011) Gold Glove Award (2011) Silver Slugger Award (2011) AL Comeback Player of the Year (2011) 3 × AL stolen base leader (2008, 2009, 2013) 30 -- 30
club (2011)
</item 41>

<item 42>
50 home run club
In Major League Baseball (MLB), the 50 home run club is the group of batters who have hit 50 or more home runs in a single season. Babe Ruth was the first to
achieve this, doing so in 1920. By reaching the milestone, he also became the first player to hit 30 and then 40 home runs in a single - season, breaking his
own record of 29 from the 1919 season. Ruth subsequently became the first player to reach the 50 home run club on four occasions, repeating the achievement in
1921, 1927 and 1928. He remained the only player to accomplish this until Mark McGwire and Sammy Sosa matched his feat in 1999 and 2001, respectively, thus
becoming the only players to achieve four consecutive 50 home run seasons. Barry Bonds hit the most home runs to join the club, collecting 73 in 2001. The most
recent player to reach the milestone is Giancarlo Stanton.
</item 42>

<item 43>
Brandon Phillips
Brandon Phillips Phillips in 2011 Free agent Second baseman Born: (1981 - 06 - 28) June 28, 1981 (age 37) Raleigh, North Carolina Bats: Right Throws: Right MLB
debut September 13, 2002, for the Cleveland Indians MLB statistics (through September 5, 2018) Batting average. 275 Hits 2,029 Home runs 211 Runs batted in 951
Stolen bases 209 Runs 1,004 Teams Cleveland Indians (2002 -- 2005) Cincinnati Reds (2006 -- 2016) Atlanta Braves (2017) Los Angeles Angels (2017) Boston Red Sox
(2018) Career highlights and awards World Series champion (2018) 3 × All - Star (2010, 2011, 2013) 4 × Gold Glove Award (2008, 2010, 2011, 2013) Silver Slugger
Award (2011) Fielding Bible Award (2008) 30 -- 30 club (2007)
</item 43>

<item 44>
2002 World Series
The 2002 World Series was the championship series of Major League Baseball (MLB)'s 2002 season. The 98th edition of the World Series, it was a best - of - seven
playoff between the American League (AL) champion Anaheim Angels and the National League (NL) champion San Francisco Giants; the Angels defeated the Giants,
four games to three, to win their first World Series championship. The series was played from October 19 -- 27, 2002, at Pacific Bell Park in San Francisco and
Edison International Field of Anaheim in Anaheim.
</item 44>

<item 45>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 45>

<item 46>
2017 Major League Baseball All-Star Game
The 2017 Major League Baseball All - Star Game was the 88th edition of the Major League Baseball All Star Game. The game was hosted by the Miami Marlins and was
played at Marlins Park on July 11, 2017. It was televised nationally by Fox. The game was the first since 2002 whose outcome did not determine home - field
advantage for the World Series; instead, the team with the better regular - season record will have home - field advantage. The Marlins were announced as the
hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred; the game was the Marlins' first time hosting, leaving the Tampa Bay Rays as the
only MLB franchise not to have hosted an All - Star game.
</item 46>

<item 47>
Buster Posey
308 Hits 1,160 Home runs 128 Runs batted in 594 Teams San Francisco Giants (2009 -- present) Career highlights and awards 5 × All - Star (2012, 2013, 2015 --
2017) 3 × World Series champion (2010, 2012, 2014) NL MVP (2012) NL Rookie of the Year (2010) 3 × Silver Slugger Award (2012, 2014, 2015) Gold Glove Award
(2016) NL Hank Aaron Award (2012) NL Comeback Player of the Year (2012) NL batting champion (2012) Golden Spikes Award (2008) Dick Howser Trophy (2008) Medals
(hide) Men's baseball Representing United States World Baseball Classic 2017 Los Angeles Team
</item 47>

<item 48>
NBA draft lottery
Under the current rules, only the top three picks are decided by the lottery, and are chosen from the 14 teams that do not make the playoffs. The team with the
worst record, or the team that holds the draft rights of the team with the worst record, has the best chance to obtain a higher draft pick. After the top three
positions are selected (from the lottery slotting system), the remainder of the first - round draft order is in inverse order of the win - loss record for the
remaining teams, or the teams who originally held the lottery rights if they were traded. The lottery does not determine the draft order in the subsequent
rounds of the draft.
</item 48>

<item 49>
Mr. Irrelevant
Mr. Irrelevant is the title bestowed each year upon the last pick of the annual National Football League draft. Although the NFL Draft dates back to 1936, the
first person to officially be given the ``Mr. Irrelevant ''title was Kelvin Kirk, pick number 487 of the 1976 draft. The current Mr. Irrelevant is Trey Quinn,
former wide receiver for the SMU Mustangs football team, who was picked 256th by the Washington Redskins in the 2018 draft.
</item 49>

<item 50>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 50>

<item 51>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 51>

<item 52>
Home run
Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run
ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks,
Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver
Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside
Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field
at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
</item 52>

<item 53>
Ichiro Suzuki
Ichiro Suzuki / ˈiːtʃɪroʊ suːˈzuːki / (鈴木一朗, Suzuki Ichirō, born October 22, 1973), often referred to mononymously as Ichiro (イチロー, Ichirō), is a Japanese
professional baseball outfielder. With 27 seasons combined in top - level professional leagues, he spent the bulk of his career with two teams: nine seasons
with the Orix Blue Wave of Nippon Professional Baseball (NPB) in Japan, where he began his career, and 12 with the Seattle Mariners of Major League Baseball
(MLB) in the United States. After playing for the Mariners, he played two and a half seasons in MLB with the New York Yankees before signing with the Miami
Marlins. Ichiro played three seasons with the Marlins before returning to the Mariners in 2018. Ichiro established a number of batting records, including MLB's
single - season record for hits with 262. He achieved 10 consecutive 200 - hit seasons, the longest streak by any player in history.
</item 53>

<item 54>
Mike Trout
Mike Trout Trout in 2018 Los Angeles Angels -- No. 27 Center fielder Born: (1991 - 08 - 07) August 7, 1991 (age 27) Vineland, New Jersey Bats: Right Throws:
Right MLB debut July 8, 2011, for the Los Angeles Angels of Anaheim MLB statistics (through September 22, 2018) Batting average. 307 Hits 1,187 Home runs 240
Runs batted in 648 Stolen bases 189 Teams Los Angeles Angels of Anaheim / Los Angeles Angels (2011 -- present) Career highlights and awards 7 × All - Star (2012
-- 2018) 2 × AL MVP (2014, 2016) AL Rookie of the Year (2012) 5 × Silver Slugger Award (2012 -- 2016) AL Hank Aaron Award (2014) AL RBI leader (2014) AL stolen
base leader (2012) 30 -- 30 club (2012) Hit for the cycle on May 21, 2013
</item 54>

<item 55>
Montreal Expos
Immediately after the minor league Triple - A Montreal Royals folded in 1960, political leaders in Montreal sought an MLB franchise, and when the National
League evaluated expansion candidates for the 1969 season, it awarded a team to Montreal. Named after the Expo 67 World's Fair, the Expos originally played at
Jarry Park Stadium before moving to Olympic Stadium in 1977. The Expos failed to post a winning record in any of their first ten seasons. The team won its only
division title in the strike - shortened 1981 season, but lost the 1981 National League Championship Series (NLCS) to the Los Angeles Dodgers. The team was sold
in 1991 by its majority, founding owner, Charles Bronfman, to a consortium headed by Claude Brochu. Felipe Alou was promoted to the team's field manager in
1992, becoming MLB's first Dominican - born manager. He led the team to four winning seasons, including 1994, where the Expos had the best record in baseball
before a players' strike ended the season. Alou became the Expos leader in games managed (1409).
</item 55>

<item 56>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (613), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 56>

<item 57>
Great American Ball Park
Statistic Player (s) / Team First game vs. Pittsburgh Pirates First hit Ken Griffey Jr. (a double) First home run Reggie Sanders, Pirates First Reds home run
Austin Kearns, later in the same game First ceremonial first pitch George H.W. Bush First at - bat Kenny Lofton (a ground out)
</item 57>

<item 58>
Lowell Palmer
Lowell Raymond Palmer (born August 18, 1947 in Sacramento, California) is a retired American Major League Baseball pitcher. The right-hander was drafted by the
Philadelphia Phillies in the 1st round (6th pick) of the 1966 amateur draft (Secondary Phase). He played for the Phillies (1969–1971), St. Louis Cardinals
(1972), Cleveland Indians (1972), and San Diego Padres (1974). Palmer was called up to the Phillies after posting a 36–17 record in 3 minor league seasons, with
534 strikeouts in 516 innings pitched, and made his major league debut on June 21, 1969.
</item 58>

<item 59>
Atlanta Braves
From 1991 to 2005, the Braves were one of the most successful teams in baseball, winning division titles an unprecedented 14 consecutive times (omitting the
strike - shortened 1994 season in which there were no official division champions), and producing the greatest pitching rotation in the history of baseball. The
Braves won the NL West 1991 -- 93 and the NL East 1995 -- 2005, and they returned to the playoffs as the National League Wild Card in 2010. The Braves advanced
to the World Series five times in the 1990s, winning the title in 1995. Since their debut in the National League in 1876, the franchise has won 17 divisional
titles, 17 National League pennants, and three World Series championships -- in 1914 as the Boston Braves, in 1957 as the Milwaukee Braves, and in 1995 in
Atlanta. The Braves are the only Major League Baseball franchise to have won the World Series in three different home cities.
</item 59>

<item 60>
List of Major League Baseball single-game home run leaders
Writers of Sporting News described hitting four home runs in a single Major League Baseball (MLB) game as ``baseball's greatest single - game accomplishment ''.
Eighteen players have accomplished the feat to date, the most recent being J.D. Martinez of the Arizona Diamondbacks on September 4, 2017 against the Los
Angeles Dodgers. No player has done this more than once in his career and no player has ever hit more than four in a game. Bobby Lowe was the first to hit four
home runs in a single game, doing so on May 30, 1894. Fans were reportedly so excited that they threw $160 in silver coins ($4,400 today) onto the field after
his fourth home run.
</item 60>

<item 61>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Cleveland Cavaliers Position Small forward League NBA (1984 - 12 - 30) December 30, 1984 (age 33) Akron,
Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron, Ohio)
NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland Cavaliers
2010 -- 2014 Miami Heat 2014 -- present Cleveland Cavaliers Career highlights and awards 3 × NBA champion (2012, 2013, 2016) 3 × NBA Finals MVP (2012, 2013,
2016) 4 × NBA Most Valuable Player (2009, 2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008,
</item 61>

<item 62>
Kobe Bryant
5 × NBA champion (2000 -- 2002, 2009, 2010) 2 × NBA Finals MVP (2009, 2010) NBA Most Valuable Player (2008) 18 × NBA All - Star (1998, 2000 -- 2016) 4 × NBA All
- Star Game MVP (2002, 2007, 2009, 2011) 11 × All - NBA First Team (2002 -- 2004, 2006 -- 2013) 2 × All - NBA Second Team (2000, 2001) 2 × All - NBA Third Team
(1999, 2005) 9 × NBA All - Defensive First Team (2000, 2003, 2004, 2006 -- 2011) 3 × NBA All - Defensive Second Team (2001, 2002, 2012) 2 × NBA scoring champion
(2006, 2007) NBA Slam Dunk Contest champion (1997) NBA All - Rookie Second Team (1997) Naismith Prep Player of the Year (1996)
</item 62>

<item 63>
Curtis Granderson
Curtis Granderson Granderson with the Toronto Blue Jays in 2018 Toronto Blue Jays -- No. 18 Outfielder Born: (1981 - 03 - 16) March 16, 1981 (age 37) Blue
Island, Illinois Bats: Left Throws: Right MLB debut September 13, 2004, for the Detroit Tigers MLB statistics (through July 7, 2018) Batting average. 252 Hits
1,711 Home runs 328 Runs batted in 893 Runs 1,145 Stolen bases 152 Teams Detroit Tigers (2004 -- 2009) New York Yankees (2010 -- 2013) New York Mets (2014 --
2017) Los Angeles Dodgers (2017) Toronto Blue Jays (2018 -- present) Career highlights and awards 3 × All - Star (2009, 2011, 2012) Silver Slugger Award (2011)
AL RBI leader (2011) Roberto Clemente Award (2016) 2 × Marvin Miller Man of the Year Award (2009, 2016)
</item 63>

<item 64>
Jackie Robinson
In 1997, MLB retired his uniform number 42 across all major league teams; he was the first pro athlete in any sport to be so honored. MLB also adopted a new
annual tradition, ``Jackie Robinson Day '', for the first time on April 15, 2004, on which every player on every team wears No. 42.
</item 64>

<item 65>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 65>

<item 66>
Major League Baseball wild card
In Major League Baseball (MLB), the wild - card teams are the two teams in each of the two leagues (American and National) that have qualified for the
postseason despite failing to win their division. Both teams in each league possess the two best winning percentages in their respective league after the three
division winners. The wild card was first instituted in MLB in 1994, with one wild - card team per league advancing to the Division Series in the postseason to
face a division winner. In 2012, the system was modified to add a second wild - card team per league and pit each league's wild - card teams against each other
in a play - in game -- the MLB wild - card game -- the winner of which would then advance to the Division Series and play the team with the best record. This
system ensures that the team with the second - best record in each league, after the three division winners and the team with the first - best record in the
league that is a non-division winner, will also get a postseason berth, even if it is n't a division champion.
</item 66>

<item 67>
Ichiro Suzuki
Between his major league career in both Japan and the United States, Ichiro has the most hits by any player in top - tier professional leagues. He also has
recorded the most hits of all Japanese born players in MLB history.
</item 67>

<item 68>
Kevin Durant
Virginia) Montrose Christian School (Rockville, Maryland) College Texas (2006 -- 2007) NBA draft 2007 / Round: 1 / Pick: 2nd overall Selected by the Seattle
SuperSonics Playing career 2007 -- present Career history 2007 -- 2016 Seattle SuperSonics / Oklahoma City Thunder 2016 -- present Golden State Warriors Career
highlights and awards NBA champion (2017) NBA Finals MVP (2017) NBA Most Valuable Player (2014) 9 × NBA All - Star (2010 -- 2018) NBA All - Star Game MVP (2012)
5 × All - NBA First Team (2010 -- 2014) 2 × All - NBA Second Team (2016, 2017) 4 × NBA scoring champion (2010 -- 2012, 2014) NBA Rookie of the Year (2008) NBA
Rookie Challenge MVP (2009) 50 -- 40 -- 90 club (2013) Consensus National College Player of the Year (2007) Consensus first - team All - American (2007) Big 12
Player of the Year (2007) No.
</item 68>

<item 69>
No-hitter
There have been two postseason no - hitters in MLB history, one by a pitcher from each league. For the AL, on October 8, 1956, Don Larsen of the New York
Yankees threw a perfect game in Game 5 of that year's World Series against the Brooklyn Dodgers. The feat had nearly been accomplished nine years earlier by the
Yankees' Bill Bevens, who came within one out of a no - hitter (though not a perfect game) against the Brooklyn Dodgers in Game 4 of the 1947 World Series, only
to lose the game on a pinch - hit double by Cookie Lavagetto. There have been other one - hitters in the World Series, with the lone hit coming earlier in the
game than in Bevens' effort. On October 6, 2010, Roy Halladay of the Philadelphia Phillies, in the first postseason appearance of his career, threw the second
no - hitter in postseason history, and first in the NL, in Game 1 of the Phillies' NLDS against the Cincinnati Reds.
</item 69>

<item 70>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 70>

<item 71>
Kevin Slowey
Kevin Michael Slowey (born May 4, 1984) is an American former professional baseball pitcher. Slowey was selected by the Minnesota Twins with the 73rd pick in
the second round of the 2005 Major League Baseball Draft. He also played for the Miami Marlins. After his playing career ended he joined the Major League
Baseball Players Association as an assistant.
</item 71>

<item 72>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 72>

<item 73>
Miguel Cabrera
José Miguel Cabrera Torres (born April 18, 1983), commonly known as Miguel Cabrera and nicknamed "Miggy", is a Venezuelan professional baseball player. He is
the first baseman for the Detroit Tigers of Major League Baseball (MLB). Since his debut in 2003 he has been a two-time American League (AL) Most Valuable
Player (MVP) award winner, a four-time AL batting champion, and an 11-time MLB All-Star. He has played at first and third base for most of his major league
career, but primarily played left and right field before 2006. He claimed the 17th MLB Triple Crown in 2012, the first to do so in 45 seasons.
</item 73>

<item 74>
Jorge Posada
Jorge Rafael Posada Villeta (born August 17, 1971) is a Puerto Rican former professional baseball catcher who played 17 seasons in Major League Baseball (MLB)
for the New York Yankees. Posada produced strong offensive numbers for his position, recording a .273 batting average, 275 home runs, and 1,065 runs batted in
(RBIs) during his career. A switch hitter, Posada was a five-time All-Star, won five Silver Slugger Awards, and was on the roster for four World Series
championship teams.
</item 74>

<item 75>
Tony Peña
410 Teams As player Pittsburgh Pirates (1980 -- 1986) St. Louis Cardinals (1987 -- 1989) Boston Red Sox (1990 -- 1993) Cleveland Indians (1994 -- 1996) Chicago
White Sox (1997) Houston Astros (1997) As manager Kansas City Royals (2002 -- 2005) As coach New York Yankees (2006 -- 2017) Career highlights and awards 5 ×
All - Star (1982, 1984 -- 1986, 1989) World Series champion (2009) 4 × Gold Glove Award (1983 -- 1985, 1991) AL Manager of the Year (2003) Member of the
Caribbean Baseball Hall of Fame Induction 2016
</item 75>

<item 76>
Kobe Bryant
Bryant was voted the league MVP in 2008 and led his team to the 2008 NBA Finals as the first seed in the Western Conference. In the 2008 Summer Olympics, he won
a gold medal as a member of the U.S. men's basketball team, occasionally referred to as ``The Redeem Team ''. He won another gold medal at the 2012 Summer
Olympics. He led the Lakers to two more championships in 2009 and 2010, winning the Finals MVP award on both occasions.
</item 76>

<item 77>
Willie Mays
Mays won two National League (NL) Most Valuable Player (MVP) awards, ended his career with 660 home runs - third at the time of his retirement and currently
fifth all - time - and won a record - tying 12 Gold Glove awards beginning in 1957, when the award was introduced.
</item 77>

<item 78>
Bill Massey (baseball)
William Henry Massey (1871–1940), was an American first baseman in Major League Baseball for the Cincinnati Reds. He played in 13 games for the 1894 Reds during
September, 1894. His minor league playing career lasted through 1909.
</item 78>

<item 79>
Roberto Clemente
317 Hits 3,000 Home runs 240 Runs batted in 1,305 Teams Pittsburgh Pirates (1955 -- 1972) Career highlights and awards 15 × All - Star (1960 -- 1967, 1969 --
1972) 2 × World Series champion (1960, 1971) NL MVP (1966) World Series MVP (1971) 12 × Gold Glove Award (1961 -- 1972) 4 × NL batting champion (1961, 1964,
1965, 1967) Pittsburgh Pirates # 21 retired Member of the National Baseball Hall of Fame Inducted 1973 Vote 92.7% (first ballot)
</item 79>

<item 80>
Major League Baseball draft
The first amateur draft was held in 1965. Unlike most sports drafts, the first - year player draft is held mid-season, in June. Another distinguishing feature
of this draft in comparison with those of other North American major professional sports leagues is its sheer size: under the current collective bargaining
agreement the draft lasts 40 rounds, plus compensatory picks. In contrast, the NFL draft lasts for seven rounds (a maximum of 256 selections), the NHL entry
draft lasts seven rounds and roughly 215 picks, and the NBA draft lasts for only two rounds (60 selections).
</item 80>

<item 81>
Don Werner
Donald Paul Werner (born March 8, 1953 in Appleton, Wisconsin) is a retired Major League Baseball catcher. He played during seven seasons at the major league
level, playing for the Cincinnati Reds and Texas Rangers (baseball). In 1978, the Reds starting catcher, Johnny Bench, sat out 20 plus games with an injury
which gave Don a starting role. On June 16 of the same year he caught the only no-hitter of Hall of Famer Tom Seaver's career. He was drafted by the Reds in the
5th round of the amateur draft. Werner played his first professional season with their Rookie League Gulf Coast Reds in 1971, and his last with Texas' Triple-A
club, the Oklahoma RedHawks in .
</item 81>

<item 82>
New York Yankees
During the off - season, the Yankees retooled their roster with several star free agent acquisitions, including CC Sabathia, Mark Teixeira, and A.J. Burnett. At
the beginning of the 2009 season, the Yankees opened the new Yankee Stadium, located just a block north on River Avenue from their former home. The Yankees set
a major league record by playing error - free ball for 18 consecutive games from May 14 to June 1, 2009. The Yankees finished first in the AL East. In the ALDS
they defeated the Twins in a sweep before moving on to the ALCS where the Yankees defeated Angels in six games. They defeated the defending champions, the
Philadelphia Phillies, in Game 6 of the World Series 7 -- 3, to take the series 4 -- 2, their 27th World Series title.
</item 82>

<item 83>
Baseball uniform
In 1916, the Cleveland Indians became the first team to add numbers on their uniforms, positioned on the left sleeve of the home uniforms only. (Okkonen, p. 36,
p. 120) In 1929, numbers were first added on the backs of uniforms by the New York Yankees and the Cleveland Indians. By 1932, all major league baseball teams
had numbers on their players' uniforms. The Brooklyn Dodgers, in 1952, became the first baseball team to add numbers to the fronts of their uniforms. In 1960,
the Chicago White Sox were the first team to place players' names on the back of their jerseys, doing so on their road jerseys; within a few years, this
practice became almost universal in MLB, though to this day the Yankees only wear names on their uniforms for Players Weekend, a yearly event where alternate
uniforms with nicknames are used.
</item 83>

<item 84>
Branch Rickey
Wesley Branch Rickey (December 20, 1881 -- December 9, 1965) was an American sports executive. He was perhaps best known for breaking Major League Baseball's
color barrier by signing African American player Jackie Robinson, for drafting the first Hispanic superstar, Roberto Clemente, for creating the framework for
the modern minor league farm system, for encouraging the Major Leagues to add new teams through his involvement in the proposed Continental League, and for
introducing the batting helmet. He was elected to the Baseball Hall of Fame in 1967.
</item 84>

<item 85>
2,000-yard club
MVP OPOY HOF Retired Ref 1973 O.J. Simpson Buffalo Bills 14 332 2,003 12 6.0 143.1 7 Yes Yes 1985 Yes 1984 Eric Dickerson Los Angeles Rams 16 379 2,105 14 5.6
131.6 14 No No 1999 Yes 1997 Barry Sanders Detroit Lions 16 335 2,053 11 6.1 128.3 Yes Yes Yes 1998 Terrell Davis Denver Broncos 16 392 2,008 21 5.1 125.5 Yes
Yes 2017 Yes 5 2003 Jamal Lewis Baltimore Ravens 16 387 2,066 14 5.3 129.1 8 No Yes No Yes 6 2009 Chris Johnson Tennessee Titans 16 358 2,006 14 5.6 125.4 No
Yes N / E No 7 2012 Adrian Peterson Minnesota Vikings 16 348 2,097 12 6.0 131.1 Yes Yes N / E No
</item 85>

<item 86>
Roberto Clemente
317 Hits 3,000 Home runs 240 Runs batted in 1,305 Teams Pittsburgh Pirates (1955 -- 1972) Career highlights and awards 15 × All - Star (1960 -- 1967, 1969 --
1972) 2 × World Series champion (1960, 1971) NL MVP (1966) World Series MVP (1971) 12 × Gold Glove Award (1961 -- 1972) 4 × NL batting champion (1961, 1964,
1965, 1967) Pittsburgh Pirates # 21 retired Member of the National Baseball Hall of Fame Induction 1973 Vote 92.7% (first ballot)
</item 86>

<item 87>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (626), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 87>

<item 88>
Bottom of the 9th '99
Baltimore Orioles center fielder Brady Anderson is featured on the cover. "Bottom of the 9th '99" does not have a Major League Baseball license, but it is
endorsed by the Major League Baseball Players Association. This game has the 1998 opening day rosters with over 700 players. This game has six playing modes:
exhibition, season, training, trade, statistics, and scenario mode.
</item 88>

<item 89>
NBA Defensive Player of the Year Award
Since its inception, the award has been given to 21 different players. Dikembe Mutombo and Ben Wallace have each won the award a record four times. Dwight
Howard is the only player to ever win the award in three consecutive seasons. Sidney Moncrief, Mark Eaton, Dennis Rodman, Hakeem Olajuwon, Alonzo Mourning, and
Kawhi Leonard have each won it twice. The most recent award recipient is Draymond Green of the Golden State Warriors.
</item 89>

<item 90>
1998 Milwaukee Brewers season
The Milwaukee Brewers' 1998 season was the first season for the franchise as a member of the National League. The Brewers finished in fifth in the NL Central,
28 games behind the Houston Astros, with a record of 74 wins and 88 losses. Before the 1998 regular season began, two new teams -- the Arizona Diamondbacks and
Tampa Bay Devil Rays -- were added by Major League Baseball. This resulted in the American League and National League having fifteen teams. However, in order
for MLB officials to continue primarily intraleague play, both leagues would need to carry a number of teams that was divisible by two, so the decision was made
to move one club from the AL Central to the NL Central.
</item 90>

<item 91>
Barry Bonds
298 Home runs 762 Hits 2,935 Runs batted in 1,996 Stolen bases 514 Teams Pittsburgh Pirates (1986 -- 1992) San Francisco Giants (1993 -- 2007) Career highlights
and awards 14 × All - Star (1990, 1992 -- 1998, 2000 -- 2004, 2007) 7 × NL MVP (1990, 1992, 1993, 2001 -- 2004) 8 × Gold Glove Award (1990 -- 1994, 1996 --
1998) 12 × Silver Slugger Award (1990 -- 1994, 1996, 1997, 2000 -- 2004) 3 × NL Hank Aaron Award (2001, 2002, 2004) 2 × NL batting champion (2002, 2004) 2 × NL
home run leader (1993, 2001) NL RBI leader (1993) MLB records 762 career home runs 73 home runs in a season 2,558 career walks 688 career intentional walks
</item 91>

<item 92>
Don McCormack
Donald Ross McCormack (born September 18, 1955 in Omak, Washington) is a former professional baseball player and coach. He was a fourth round draft pick in the
1974 Major League Baseball Draft, by the Philadelphia Phillies. On September 30, 1980, the 25-year-old McCormack made his major league debut with the Phillies.
However, he would end up playing only 5 games total in the majors (in 1980 and 1981 with the Phillies), while spending most of nine years playing in the minor
leagues in the Philadelphia and Detroit Tigers farm systems.
</item 92>

<item 93>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 93>

<item 94>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 94>

<item 95>
Derek Jeter
310 Hits 3,465 Home runs 260 Runs batted in 1,311 Teams New York Yankees (1995 -- 2014) Career highlights and awards 14 × All - Star (1998 -- 2002, 2004, 2006
-- 2012, 2014) 5 × World Series champion (1996, 1998 -- 2000, 2009) World Series MVP (2000) AL Rookie of the Year (1996) 5 × Gold Glove Award (2004 -- 2006,
2009 -- 2010) 5 × Silver Slugger Award (2006 -- 2009, 2012) 2 × AL Hank Aaron Award (2006, 2009) Roberto Clemente Award (2009) New York Yankees No. 2 retired
New York Yankees captain (2003 -- 2014)
</item 95>

<item 96>
Major League Baseball
Major League Baseball (MLB) is a professional baseball organization, the oldest of the four major professional sports leagues in the United States and Canada. A
total of 30 teams play in the National League (NL) and American League (AL), with 15 teams in each league. The NL and AL operated as separate legal entities
from 1876 and 1901 respectively. After cooperating but remaining legally separate entities since 1903, the leagues merged into a single organization led by the
Commissioner of Baseball in 2000. The organization also oversees Minor League Baseball, which comprises about 240 teams affiliated with the Major League clubs.
With the World Baseball Softball Confederation, MLB manages the international World Baseball Classic tournament.
</item 96>

<item 97>
Exhibition game
Several MLB teams used to play regular exhibition games during the year against nearby teams in the other major league, but regular-season interleague play has
made such games unnecessary. The two Canadian MLB teams, the Toronto Blue Jays of the American League and the Montreal Expos of the National League, met
annually to play the Pearson Cup exhibition game; this tradition ended when the Expos moved to Washington DC for the 2005 season. Similarly, the New York
Yankees played in the Mayor's Trophy Game against various local rivals from 1946 to 1983.
</item 97>

<item 98>
Jake Odorizzi
Jacob Todd Odorizzi (born March 27, 1990) is an American professional baseball pitcher for the Minnesota Twins of Major League Baseball (MLB). He made his MLB
debut in 2012 with the Kansas City Royals, and also played for the Tampa Bay Rays from 2013 through 2017.
</item 98>

<item 99>
2016 Major League Baseball All-Star Game
The 2016 Major League Baseball All - Star Game was the 87th edition of the Major League Baseball All - Star Game. The game was hosted by the San Diego Padres
and was played at Petco Park on July 12, 2016. It was televised nationally on Fox. The American League All - Stars defeated the National League All - Stars by a
score of 4 -- 2 to win home field advantage for the 2016 World Series (which went to the Cleveland Indians). This was also the last time home - field advantage
for the World Series was determined by the outcome of the All - Star Game.
</item 99>

<item 100>
Manny Machado
Manuel Arturo Machado (Spanish: (maˈtʃaðo); born July 6, 1992) is a Dominican - American professional baseball third baseman and shortstop for the Baltimore
Orioles of Major League Baseball (MLB). He was very highly recruited from an early age and attended Brito High School in Miami and was drafted by the Orioles
with the third overall pick in the 2010 Major League Baseball draft. He bats and throws right - handed. He was raised in Miami, Florida.
</item 100>
=== END ITEM id=3f0edaa2634a82aa ===
