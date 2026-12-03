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

This file has 5 items.

=== ITEM id=d5012216920e6a16 ===
Gold sentences and facts:
Sentence 0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 0.0: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx.
  Fact 0.1: The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 0.2: The Yankees are one of two major league clubs based in New York City.
  Fact 0.3: The other New York City major league club is the National League (NL)'s New York Mets.
  Fact 0.4: In the season, the club began play in the AL as the Baltimore Orioles.
  Fact 0.5: The early Baltimore Orioles were not related to the modern Baltimore Orioles.
  Fact 0.6: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 0.7: Frank Farrell and Bill Devery moved the franchise to New York City.
  Fact 0.8: Frank Farrell and Bill Devery renamed the club the New York Highlanders.
  Fact 0.9: The Highlanders were officially renamed the Yankees in a year not stated in the sentence.
Sentence 1: Pete Rose holds the Major League record for most career hits, with 4,256. Rose and Ty Cobb are the only players with 4,000 career hits. George Davis was the first switch hitter to collect 2,000 hits, doing so during the 1902 season. Ichiro Suzuki is the current active leader.
  Fact 1.0: Pete Rose holds the Major League record for most career hits, with 4,256.
  Fact 1.1: Rose and Ty Cobb are the only players with 4,000 career hits.
  Fact 1.2: George Davis was the first switch hitter to collect 2,000 hits.
  Fact 1.3: George Davis collected 2,000 hits during the 1902 season.
  Fact 1.4: Ichiro Suzuki is the current active leader in career hits.
Sentence 2: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 2.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 2.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 2.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 2.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 2.4: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 2.5: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 19 World Series and won 6.
  Fact 2.6: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.
Sentence 3: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 3.0: MVP voting takes place before the postseason.
  Fact 3.1: MVP results are not announced until after the World Series.
  Fact 3.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 3.3: The BBWAA reduced the number of writers polled to two per league city in 1961.
  Fact 3.4: The BBWAA does not offer a clear-cut definition of what 'most valuable' means.
  Fact 3.5: The BBWAA leaves the judgment of what 'most valuable' means to the individual voters.

Retrieved items:
<item 1>
LeBron James
LeBron Raymone James Sr. (/ ləˈbrɒn /; born December 30, 1984) is an American professional basketball player for the Los Angeles Lakers of the National
Basketball Association (NBA). Often considered the best basketball player in the world and regarded by some as the greatest player of all time, James' NBA
accomplishments are extensive and include four NBA Most Valuable Player Awards, three NBA Finals MVP Awards, two Olympic gold medals, three All - Star Game MVP
awards, and an NBA scoring title. He is the all - time NBA playoffs scoring leader and has amassed fourteen NBA All - Star Game appearances, twelve All - NBA
First Team designations, and five All - Defensive First Team honors.
</item 1>

<item 2>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 2>

<item 3>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (613), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 3>

<item 4>
2,000-yard club
List of players with 2,000 or more rushing yards in a season No. Season Player Team Games Att. Yds. TDs Y / A Y / G Fumb. MVP OPOY HOF Retired Ref 1973 O.J.
</item 4>

<item 5>
List of Major League Baseball career strikeouts by batters leaders
Reggie Jackson holds the record for the most career strikeouts by a batter with 2,597. Jim Thome (2,548), Adam Dunn (2,379), Sammy Sosa (2,306), Alex Rodriguez
(2,287) and Andres Galarraga (2,003) are the only other hitters to strikeout over 2,000 times.
</item 5>

<item 6>
Kevin Durant
Virginia) Montrose Christian School (Rockville, Maryland) College Texas (2006 -- 2007) NBA draft 2007 / Round: 1 / Pick: 2nd overall Selected by the Seattle
SuperSonics Playing career 2007 -- present Career history 2007 -- 2016 Seattle SuperSonics / Oklahoma City Thunder 2016 -- present Golden State Warriors Career
highlights and awards NBA champion (2017) NBA Finals MVP (2017) NBA Most Valuable Player (2014) 9 × NBA All - Star (2010 -- 2018) NBA All - Star Game MVP (2012)
5 × All - NBA First Team (2010 -- 2014) 2 × All - NBA Second Team (2016, 2017) 4 × NBA scoring champion (2010 -- 2012, 2014) NBA Rookie of the Year (2008) NBA
Rookie Challenge MVP (2009) 50 -- 40 -- 90 club (2013) Consensus National College Player of the Year (2007) Consensus first - team All - American (2007) Big 12
Player of the Year (2007) No.
</item 6>

<item 7>
Willie Mays
Mays won two National League (NL) Most Valuable Player (MVP) awards, ended his career with 660 home runs - third at the time of his retirement and currently
fifth all - time - and won a record - tying 12 Gold Glove awards beginning in 1957, when the award was introduced.
</item 7>

<item 8>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 8>

<item 9>
List of National Basketball Association annual scoring leaders
At 21 years and 197 days, Durant is the youngest scoring leader in NBA history, averaging 30.1 points in the 2009 -- 10 season. Russell Westbrook led the league
with an average of 31.6 points in the 2016 -- 17 season, when he also became the second NBA player to average a triple - double in a season. The most recent
champion is James Harden.
</item 9>

<item 10>
List of La Liga top scorers
La Liga's all - time top goalscorer is Lionel Messi, who also holds the record for most goals scored in a season with 50 goals in 2011 - 12. Athletic Bilbao's
Telmo Zarra, who was the competition's all - time top scorer until 2014, was top scorer in six seasons between 1945 and 1953. Four other players -- Lionel
Messi, Real Madrid's Alfredo Di Stéfano, Quini of Sporting de Gijón and Barcelona, and Hugo Sánchez of Atlético Madrid and Real Madrid -- each finished as top
scorer in five seasons.
</item 10>

<item 11>
Tom Brady
Over his career, Brady has won two league MVP awards, five Super Bowls, and four Super Bowl MVP Awards. A 12 - time Pro Bowler, Brady has also twice led the NFL
in passing yardage. As of November 2017, he currently owns the third - highest career passer rating (97.9) among quarterbacks with at least 1,500 career passing
attempts. He has thrown for more passing yards and touchdowns than any quarterback in NFL postseason history; he also has won more playoff games than any other
quarterback. As a result of his highly successful career, Brady is rated among the greatest quarterbacks of all time.
</item 11>

<item 12>
Hart Memorial Trophy
Wayne Gretzky won the award a record nine times during his career, eight consecutively. He has been named MVP more times than any other player in the history of
the other three North American major professional leagues (Major League Baseball (MLB), National Basketball Association, and National Football League). Barry
Bonds is second, having won the MVP award seven times in the MLB. Gretzky and his Edmonton Oilers teammate Mark Messier are the only players to win the Hart
Trophy with more than one team.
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
Kobe Bryant
Bryant was voted the league MVP in 2008 and led his team to the 2008 NBA Finals as the first seed in the Western Conference. In the 2008 Summer Olympics, he won
a gold medal as a member of the U.S. men's basketball team, occasionally referred to as ``The Redeem Team ''. He won another gold medal at the 2012 Summer
Olympics. He led the Lakers to two more championships in 2009 and 2010, winning the Finals MVP award on both occasions.
</item 14>

<item 15>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (626), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 15>

<item 16>
50 home run club
In Major League Baseball (MLB), the 50 home run club is the group of batters who have hit 50 or more home runs in a single season. Babe Ruth was the first to
achieve this, doing so in 1920. By reaching the milestone, he also became the first player to hit 30 and then 40 home runs in a single - season, breaking his
own record of 29 from the 1919 season. Ruth subsequently became the first player to reach the 50 home run club on four occasions, repeating the achievement in
1921, 1927 and 1928. He remained the only player to accomplish this until Mark McGwire and Sammy Sosa matched his feat in 1999 and 2001, respectively, thus
becoming the only players to achieve four consecutive 50 home run seasons. Barry Bonds hit the most home runs to join the club, collecting 73 in 2001. The most
recent player to reach the milestone is Giancarlo Stanton.
</item 16>

<item 17>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. Dirk Nowitzki and LeBron James both hold the record for most All - Star Game selections among active players, with 13 selections. Bob
Cousy, John Havlicek, and LeBron James are tied for the most consecutive games actually played, appearing in 13 straight All - Star Games. Tim Duncan also
played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named to All - Star Game rosters, but never
actually played in the game due to injury.
</item 17>

<item 18>
List of National Basketball Association annual scoring leaders
Wilt Chamberlain holds the all - time records for total points scored (4,029) and points per game (50.4) in a season; both records were achieved in the 1961 --
62 season. He also holds the rookie records for points per game when he averaged 37.6 points in the 1959 -- 60 season. Among active players, Kevin Durant has
the highest point total (2,593) and the highest scoring average (32.0) in a season; both were achieved in the 2013 -- 14 season.
</item 18>

<item 19>
Jackie Robinson
Robinson had an exceptional 10 - year MLB career. He was the recipient of the inaugural MLB Rookie of the Year Award in 1947, was an All - Star for six
consecutive seasons from 1949 through 1954, and won the National League Most Valuable Player Award in 1949 -- the first black player so honored. Robinson played
in six World Series and contributed to the Dodgers' 1955 World Series championship.
</item 19>

<item 20>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 20>

<item 21>
List of Major League Baseball single-game hits leaders
43 different players have recorded at least six hits in an extra-inning Major League Baseball (MLB) game to date. Only Jimmie Foxx has accomplished the feat
more than once in his career and no player has ever amassed more than nine hits in a game, with Johnny Burnett holding that distinction. Kirby Puckett is the
only player to collect six hits in both a nine - inning and an extra-inning game.
</item 21>

<item 22>
Derek Jeter
310 Hits 3,465 Home runs 260 Runs batted in 1,311 Teams New York Yankees (1995 -- 2014) Career highlights and awards 14 × All - Star (1998 -- 2002, 2004, 2006
-- 2012, 2014) 5 × World Series champion (1996, 1998 -- 2000, 2009) World Series MVP (2000) AL Rookie of the Year (1996) 5 × Gold Glove Award (2004 -- 2006,
2009 -- 2010) 5 × Silver Slugger Award (2006 -- 2009, 2012) 2 × AL Hank Aaron Award (2006, 2009) Roberto Clemente Award (2009) New York Yankees No. 2 retired
New York Yankees captain (2003 -- 2014)
</item 22>

<item 23>
Winning streak
The longest winning streak in Major League Baseball that does not include a tie is 22 games, achieved by the Cleveland Indians in 2017, which is also the
longest winning streak in the American League. The National League record for consecutive wins without a tie is 21 games, by the 1935 Chicago Cubs.
</item 23>

<item 24>
Kobe Bryant
5 × NBA champion (2000 -- 2002, 2009, 2010) 2 × NBA Finals MVP (2009, 2010) NBA Most Valuable Player (2008) 18 × NBA All - Star (1998, 2000 -- 2016) 4 × NBA All
- Star Game MVP (2002, 2007, 2009, 2011) 11 × All - NBA First Team (2002 -- 2004, 2006 -- 2013) 2 × All - NBA Second Team (2000, 2001) 2 × All - NBA Third Team
(1999, 2005) 9 × NBA All - Defensive First Team (2000, 2003, 2004, 2006 -- 2011) 3 × NBA All - Defensive Second Team (2001, 2002, 2012) 2 × NBA scoring champion
(2006, 2007) NBA Slam Dunk Contest champion (1997) NBA All - Rookie Second Team (1997) Naismith Prep Player of the Year (1996)
</item 24>

<item 25>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 25>

<item 26>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 26>

<item 27>
List of Major League Baseball career hits leaders
Pete Rose holds the Major League record for most career hits, with 4,256. Rose and Ty Cobb are the only players with 4,000 career hits. George Davis was the
first switch hitter to collect 2,000 hits, doing so during the 1902 season. Ichiro Suzuki is the current active leader.
</item 27>

<item 28>
Barry Bonds
298 Home runs 762 Hits 2,935 Runs batted in 1,996 Stolen bases 514 Teams Pittsburgh Pirates (1986 -- 1992) San Francisco Giants (1993 -- 2007) Career highlights
and awards 14 × All - Star (1990, 1992 -- 1998, 2000 -- 2004, 2007) 7 × NL MVP (1990, 1992, 1993, 2001 -- 2004) 8 × Gold Glove Award (1990 -- 1994, 1996 --
1998) 12 × Silver Slugger Award (1990 -- 1994, 1996, 1997, 2000 -- 2004) 3 × NL Hank Aaron Award (2001, 2002, 2004) 2 × NL batting champion (2002, 2004) 2 × NL
home run leader (1993, 2001) NL RBI leader (1993) MLB records 762 career home runs 73 home runs in a season 2,558 career walks 688 career intentional walks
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
2,000-yard club
MVP OPOY HOF Retired Ref 1973 O.J. Simpson Buffalo Bills 14 332 2,003 12 6.0 143.1 7 Yes Yes 1985 Yes 1984 Eric Dickerson Los Angeles Rams 16 379 2,105 14 5.6
131.6 14 No No 1999 Yes 1997 Barry Sanders Detroit Lions 16 335 2,053 11 6.1 128.3 Yes Yes Yes 1998 Terrell Davis Denver Broncos 16 392 2,008 21 5.1 125.5 Yes
Yes 2017 Yes 5 2003 Jamal Lewis Baltimore Ravens 16 387 2,066 14 5.3 129.1 8 No Yes No Yes 6 2009 Chris Johnson Tennessee Titans 16 358 2,006 14 5.6 125.4 No
Yes N / E No 7 2012 Adrian Peterson Minnesota Vikings 16 348 2,097 12 6.0 131.1 Yes Yes N / E No
</item 30>

<item 31>
Ichiro Suzuki
Between his major league career in both Japan and the United States, Ichiro has the most hits by any player in top - tier professional leagues. He also has
recorded the most hits of all Japanese born players in MLB history.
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
List of National Basketball Association longest winning streaks
This is a list of the longest winning streaks in National Basketball Association (NBA) history. The list includes streaks that started at the end of one season
and carried over into the following season. There are two lists, streaks that consist entirely of regular - season games and streaks made up of playoff games
only. The Los Angeles Lakers hold the record for the longest winning streak in NBA history. They won 33 straight games in the 1971 -- 72 season, compiling a
season - best 69 -- 13 record and went on to win the NBA Finals. In the 2016 -- 17 season, the Golden State Warriors posted a season - best 67 -- 15 regular -
season record and began the 2017 playoffs with a 15 game win - streak, the most consecutive wins in NBA playoff history. They went on to win the NBA
Championship with a 16 -- 1 (. 941 winning percentage) record, the best playoff record in NBA history.
</item 33>

<item 34>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 34>

<item 35>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 35>

<item 36>
List of Major League Baseball single-game home run leaders
Writers of Sporting News described hitting four home runs in a single Major League Baseball (MLB) game as ``baseball's greatest single - game accomplishment ''.
Eighteen players have accomplished the feat to date, the most recent being J.D. Martinez of the Arizona Diamondbacks on September 4, 2017 against the Los
Angeles Dodgers. No player has done this more than once in his career and no player has ever hit more than four in a game. Bobby Lowe was the first to hit four
home runs in a single game, doing so on May 30, 1894. Fans were reportedly so excited that they threw $160 in silver coins ($4,400 today) onto the field after
his fourth home run.
</item 36>

<item 37>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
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
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. LeBron James holds the record for most All - Star Game selections among active players, with 14 selections. LeBron James also holds the
record for most consecutive games played, with 14. Bob Cousy and John Havlicek are tied for second most consecutive games actually played, appearing in 13
straight All - Star Games. Tim Duncan also played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named
to All - Star Game rosters, but never actually played in the game due to injury.
</item 39>

<item 40>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 40>

<item 41>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 41>

<item 42>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 42>

<item 43>
Moses Malone
Malone led the NBA in rebounding six times, including a then - record five straight seasons (1981 -- 1985). He finished his career as the all - time leader in
offensive rebounds after leading both the ABA and NBA in the category a combined nine times. Malone was nicknamed ``Chairman of the Boards ''for his rebounding
prowess. Combining his ABA and NBA statistics, he ranks seventh all - time in career points (29,580) and third in total rebounds (17,834). He was named to both
the ABA All - Time Team and the NBA's 50th Anniversary All - Time Team.
</item 43>

<item 44>
List of highest-scoring NBA games
The highest - scoring regular season game is the triple - overtime game between the Detroit Pistons and the Denver Nuggets on December 13, 1983. The two teams
combined to score 370 points, with the Pistons defeating the Nuggets 186 -- 184. An NBA - record four players scored over 40 points in the game, including the
Nuggets' Kiki Vandeweghe with a game - high 51. The two teams also set several other NBA records, including the most points scored by one team (186 points), the
most points scored by a losing team (184), the most field goals by two teams (142), most field goals by one team (74) and most assists by two teams (93).
</item 44>

<item 45>
Home run
Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run
ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks,
Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver
Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside
Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field
at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
</item 45>

<item 46>
Kobe Bryant
Kobe Bean Bryant (born August 23, 1978) is an American retired professional basketball player and businessman. He played his entire 20 - year career with the
Los Angeles Lakers of the National Basketball Association (NBA). He entered the NBA directly from high school and won five NBA championships with the Lakers.
Bryant is an 18 - time All - Star, 15 - time member of the All - NBA Team, and 12 - time member of the All - Defensive team. He led the NBA in scoring during
two seasons, and ranks third on the league's all - time regular season scoring and fourth on the all - time postseason scoring list. He holds the NBA record for
the most seasons playing with one franchise for an entire career, and is widely regarded as one of the greatest basketball players of all time. Bryant is the
first guard in NBA history to play for at least 20 seasons.
</item 46>

<item 47>
Kobe Bryant
With career averages of 25.0 points, 5.2 rebounds, 4.7 assists, and 1.4 steals per game, he is considered one of the most complete players in NBA history. He
was the first player in NBA history to have at least 30,000 career points and 6,000 career assists, and is one of only four players with 25,000 points, 6,000
rebounds and 6,000 assists. Bryant led the NBA in scoring during the 2005 -- 06 and 2006 -- 07 seasons. His 81 - point performance against Toronto in 2006 was
the second - highest in NBA history, behind only Chamberlain's 100. He has scored at least 50 points 24 times in his career, which is third in league history
behind Jordan (31) and Chamberlain (118); six times Bryant scored at least 60. He was just the third player in NBA history to average 40 points in a calendar
month, which he has accomplished four times.
</item 47>

<item 48>
List of Major League Baseball all-time leaders in home runs by pitchers
Wes Ferrell holds the all - time Major League Baseball record for home runs hit while playing the position of pitcher. He hit 37 as a pitcher. Baseball Hall of
Famers Bob Lemon and Warren Spahn are tied for second with 35 career home runs apiece. Red Ruffing, Earl Wilson, and Don Drysdale are the only other pitchers to
hit at least 25 home runs. Jack Stivetts hit a total of 35 home runs in his playing career, 21 as a pitcher.
</item 48>

<item 49>
List of Major League Baseball career on-base percentage leaders
Barry Bonds led the National League (NL) in ten seasons, a NL record. Williams also posted the then - highest single - season on - base percentage of. 5528 in
1941, a record that stood for 61 years until Bonds broke it with a. 5817 OBP in 2002. Bonds broke his own record in 2004, setting the current single - season
mark of. 6094.
</item 49>

<item 50>
NBA Defensive Player of the Year Award
Since its inception, the award has been given to 21 different players. Dikembe Mutombo and Ben Wallace have each won the award a record four times. Dwight
Howard is the only player to ever win the award in three consecutive seasons. Sidney Moncrief, Mark Eaton, Dennis Rodman, Hakeem Olajuwon, Alonzo Mourning, and
Kawhi Leonard have each won it twice. The most recent award recipient is Draymond Green of the Golden State Warriors.
</item 50>
=== END ITEM id=d5012216920e6a16 ===

=== ITEM id=f8875440362affc2 ===
Gold sentences and facts:
Sentence 0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 0.0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark.
  Fact 0.1: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 0.2: Fort Hill was the home from 1825 to 1850 of John C. Calhoun.
  Fact 0.3: John C. Calhoun was a leading national politician of the period.
  Fact 0.4: Fort Hill is now a museum and library maintained in John C. Calhoun's memory.
Sentence 1: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 1.0: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries.
  Fact 1.1: In March's Super Tuesday, Kerry won the Minnesota caucuses.
  Fact 1.2: Dean withdrew from the race two weeks before Super Tuesday.
  Fact 1.3: Dean won his home state of Vermont.
  Fact 1.4: Edwards finished only slightly behind Kerry in Georgia.
  Fact 1.5: Edwards failed to win a single state other than South Carolina.
  Fact 1.6: Edwards chose to withdraw from the presidential race.
  Fact 1.7: Sharpton followed Edwards in withdrawing from the presidential race a couple weeks later.
  Fact 1.8: Kuninch did not leave the race officially until July.
Sentence 2: WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
  Fact 2.0: WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States.
  Fact 2.1: WEKL is licensed by the Federal Communications Commission (FCC) to Augusta, Georgia.
  Fact 2.2: WEKL broadcasts on 102.3 MHz with an ERP of 1.5 kW.
  Fact 2.3: WEKL's studios are located at the Augusta Corporate Center.
  Fact 2.4: The market's other iHeartMedia owned sister stations in Augusta are located at the Augusta Corporate Center.
  Fact 2.5: WEKL's transmitter is located in Augusta near Fort Gordon.
Sentence 3: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 3.0: The comparison table lists Clemson University and University of South Carolina.
  Fact 3.1: Clemson University is located in Clemson; University of South Carolina is located in Columbia.
  Fact 3.2: Clemson University has 23,406 students; University of South Carolina has 34,618 students.
  Fact 3.3: Clemson University's school colors are Clemson Orange and Regalia; University of South Carolina's are Garnet and Black.
  Fact 3.4: Clemson University's nickname is Tigers; University of South Carolina's nickname is Gamecocks.
  Fact 3.5: Clemson University's mascot is The Tiger and The Tiger Cub; University of South Carolina's mascot is Cocky.
  Fact 3.6: Clemson University has 5 national championships; University of South Carolina has 10.

Retrieved items:
<item 1>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 1>

<item 2>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 2>

<item 3>
Clemson–South Carolina rivalry
College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia
Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
</item 3>

<item 4>
University of Kansas
The University of Kansas (KU) is a public research university and the largest in the U.S. state of Kansas. KU branch campuses are located in the towns of
Lawrence, Wichita, Overland Park, Salina, and Kansas City, Kansas, with the main campus located in Lawrence on Mount Oread, the highest location in Lawrence.
Founded March 21, 1865, the university was opened in 1866, under a charter granted by the Kansas State Legislature in 1864 following enabling legislation passed
in 1863 under the Kansas State Constitution, adopted two years after the 1861 admission of the former Kansas Territory as the 34th state into the Union
following a very famous bloody internal civil war known as "Bleeding Kansas" during the 1850s.
</item 4>

<item 5>
NCAA Division I Women's Basketball Tournament
NCAA Division I Women's Basketball Tournament Current season, competition or edition: 2018 NCAA Division I Women's Basketball Tournament Sport Women's
Basketball Founded 1982 No. of teams 64 Country NCAA Division I (USA) Most recent champion (s) South Carolina (1st) Most titles Connecticut (11) TV partner (s)
ESPN, ESPN2, ESPNU, WatchESPN Official website NCAA.com
</item 5>

<item 6>
Missouri Western State University
Missouri Western State University was founded in 1915 as a two-year institution called St. Joseph Junior College and held courses in the original location of
Central High School at 13th and Patee. In 1933 when Central High School moved to its current location the junior college relocated to the Robidoux Polytechnic
High School building at 10th Street between Edmond and Charles. In 1917 it adopted the Griffon as its mascot.
</item 6>

<item 7>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 7>

<item 8>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 8>

<item 9>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 9>

<item 10>
Pennsylvania State University
The Pennsylvania State University (commonly referred to as Penn State or PSU) is a state - related, land - grant, doctoral university with campuses and
facilities throughout Pennsylvania. Founded in 1855, the university has a stated threefold mission of teaching, research, and public service. Its instructional
mission includes undergraduate, graduate, professional and continuing education offered through resident instruction and online delivery. Its University Park
campus, the flagship campus, lies within the Borough of State College and College Township. It has two law schools: Penn State Law, on the school's University
Park campus, and Dickinson Law, located in Carlisle, 90 miles south of State College. The College of Medicine is located in Hershey. Penn State has another 19
commonwealth campuses and 5 special mission campuses located across the state. Penn State has been labeled one of the ``Public Ivies, ''a publicly funded
university considered as providing a quality of education comparable to those of the Ivy League.
</item 10>
=== END ITEM id=f8875440362affc2 ===

=== ITEM id=efacbe6cc68692b5 ===
Gold sentences and facts:
Sentence 0: The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
  Fact 0.0: The 2018 Major League Baseball season began on March 29, 2018.
  Fact 0.1: The 2018 Major League Baseball season is scheduled to end on September 30.
  Fact 0.2: The Postseason will begin on October 2.
  Fact 0.3: The 2018 World Series is set to begin on October 23.
  Fact 0.4: A potential Game 7 of the 2018 World Series is scheduled on October 31.
Sentence 1: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 1.0: MVP voting takes place before the postseason.
  Fact 1.1: MVP results are not announced until after the World Series.
  Fact 1.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 1.3: The BBWAA reduced the number of writers polled to two per league city in 1961.
  Fact 1.4: The BBWAA does not offer a clear-cut definition of what "most valuable" means.
  Fact 1.5: The BBWAA leaves the judgment of what "most valuable" means to individual voters.
Sentence 2: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 2.0: The New York Yankees are an American professional baseball team based in the Bronx, New York City.
  Fact 2.1: The New York Yankees compete in Major League Baseball as a member club of the American League East division.
  Fact 2.2: The New York Yankees are one of two major league clubs based in New York City; the other is the National League's New York Mets.
  Fact 2.3: In an unspecified season, the club began play in the American League as the Baltimore Orioles (no relation to the modern Baltimore Orioles).
  Fact 2.4: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 2.5: Frank Farrell and Bill Devery moved the franchise to New York City.
  Fact 2.6: Frank Farrell and Bill Devery renamed the club the New York Highlanders.
  Fact 2.7: The Highlanders were officially renamed the Yankees in an unspecified year.
Sentence 3: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 3.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 3.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 3.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 3.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 3.4: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 3.5: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 19 World Series and won 6.
  Fact 3.6: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.

Retrieved items:
<item 1>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series, it was played between
October 24 and November 1. The series was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL)
champion Houston Astros. It was sponsored by the Internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 1>

<item 2>
Major League Baseball
Major League Baseball (MLB) is a professional baseball organization, the oldest of the four major professional sports leagues in the United States and Canada. A
total of 30 teams play in the National League (NL) and American League (AL), with 15 teams in each league. The NL and AL operated as separate legal entities
from 1876 and 1901 respectively. After cooperating but remaining legally separate entities since 1903, the leagues merged into a single organization led by the
Commissioner of Baseball in 2000. The organization also oversees Minor League Baseball, which comprises about 240 teams affiliated with the Major League clubs.
With the World Baseball Softball Confederation, MLB manages the international World Baseball Classic tournament.
</item 2>

<item 3>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 3>

<item 4>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series was played between October
24 and November 1. It was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL) champion
Houston Astros. It was sponsored by the internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 4>

<item 5>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 5>

<item 6>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 6>

<item 7>
Opening Day
Major League Baseball had most of its teams open the 2011 season on a Thursday (March 31) or Friday (April 1) rather than the traditional Monday, in order to
prevent the World Series from extending into November. Similarly, most teams opened the 2012 season on Thursday (April 5) or Friday (April 6). However,
subsequent seasons through 2017 returned to Monday openers for most teams. For the 2018 season, all 30 teams were scheduled to open the season on Thursday,
March 29 (the earliest domestic start for a regular season in MLB history, and the first time since 1968 that all major league teams were scheduled to start the
season on the same day, although two games were subsequently rained out and postponed to Friday, March 30).
</item 7>

<item 8>
Major League Baseball schedule
The Major League Baseball (MLB) season schedule consists of 162 games for each of the 30 teams in the American League (AL) and National League (NL), played over
approximately six months -- a total of 2,430 games, plus the postseason. The regular season runs from late March / early April to late September / early
October, followed by the postseason which can run to early November. The season begins with the official Opening Day, and, as of 2018, runs 261⁄2 weeks through
the last Sunday of September or first Sunday of October. One or more International Opener games may be scheduled outside the United States before the official
Opening Day. It is possible for a given team to play a maximum of 20 games in the postseason in a given year, provided the team is a wild card and advances to
each of the Division Series, Championship Series, and World Series with each series going the distance (5 games in the Division Series, 7 games in the League
Championship Series / World Series).
</item 8>

<item 9>
2018 Major League Baseball season
The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World
Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
</item 9>

<item 10>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 10>
=== END ITEM id=efacbe6cc68692b5 ===

=== ITEM id=b4ce933f30654fa3 ===
Gold sentences and facts:
Sentence 0: The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh on 20 November 1947 in Westminster Abbey. Given the rationing of clothing at the time, she still had to purchase the material using ration coupons. The dress was designed by Norman Hartnell. Hartnell's signature was said to be embroidery, and he enjoyed "working with soft, floating fabrics, particularly tulle and chiffon, and with plain, lustrous silks". The dress was made of soft Damascus Prokar, with a high neckline, tailored bodice and a short train.
  Fact 0.0: The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh.
  Fact 0.1: The wedding took place on 20 November 1947.
  Fact 0.2: The wedding took place in Westminster Abbey.
  Fact 0.3: Given the rationing of clothing at the time, Princess Elizabeth still had to purchase the material using ration coupons.
  Fact 0.4: The wedding dress was designed by Norman Hartnell.
  Fact 0.5: Hartnell's signature was said to be embroidery.
  Fact 0.6: Hartnell enjoyed "working with soft, floating fabrics, particularly tulle and chiffon, and with plain, lustrous silks".
  Fact 0.7: The wedding dress was made of soft Damascus Prokar.
  Fact 0.8: The wedding dress had a high neckline, a tailored bodice and a short train.
Sentence 1: Elizabeth II (Elizabeth Alexandra Mary; born 21 April 1926) has been Queen of the United Kingdom, Canada, Australia, and New Zealand since 6 February 1952. Additionally, she is Head of the Commonwealth and Queen of 12 countries that have become independent since her accession: Jamaica, Barbados, the Bahamas, Grenada, Papua New Guinea, Solomon Islands, Tuvalu, Saint Lucia, Saint Vincent and the Grenadines, Belize, Antigua and Barbuda, and Saint Kitts and Nevis.
  Fact 1.0: Elizabeth II (Elizabeth Alexandra Mary) was born 21 April 1926.
  Fact 1.1: Elizabeth II has been Queen of the United Kingdom since 6 February 1952.
  Fact 1.2: Elizabeth II has been Queen of Canada since 6 February 1952.
  Fact 1.3: Elizabeth II has been Queen of Australia since 6 February 1952.
  Fact 1.4: Elizabeth II has been Queen of New Zealand since 6 February 1952.
  Fact 1.5: Elizabeth II is Head of the Commonwealth.
  Fact 1.6: Elizabeth II is Queen of 12 countries that have become independent since her accession.
  Fact 1.7: The 12 countries include Jamaica, Barbados, the Bahamas, Grenada, Papua New Guinea, Solomon Islands, Tuvalu, Saint Lucia, Saint Vincent and the Grenadines, Belize, Antigua and Barbuda, and Saint Kitts and Nevis.

Retrieved items:
<item 1>
George VI
Albert assumed the regnal name "George VI" to emphasise continuity with his father and restore confidence in the monarchy. The beginning of George VI's reign
was taken up by questions surrounding his predecessor and brother, whose titles, style and position were uncertain. He had been introduced as "His Royal
Highness Prince Edward" for the abdication broadcast, but George VI felt that by abdicating and renouncing the succession Edward had lost the right to bear
royal titles, including "Royal Highness". In settling the issue, George's first act as king was to confer upon his brother the title and style "His Royal
Highness The Duke of Windsor", but the Letters Patent creating the dukedom prevented any wife or children from bearing royal styles. George VI was also forced
to buy from Edward the royal residences of Balmoral Castle and Sandringham House, as these were private properties and did not pass to George VI automatically.
Three days after his accession, on his 41st birthday, he invested his wife, the new queen consort, with the Order of the Garter.
</item 1>

<item 2>
Wedding dress of Princess Elizabeth
The wedding dress of Princess Elizabeth was worn by the future Queen Elizabeth II at her wedding to Philip Mountbatten, Duke of Edinburgh on 20 November 1947 in
Westminster Abbey. Given the rationing of clothing at the time, she still had to purchase the material using ration coupons. The dress was designed by Norman
Hartnell. Hartnell's signature was said to be embroidery, and he enjoyed "working with soft, floating fabrics, particularly tulle and chiffon, and with plain,
lustrous silks". The dress was made of soft Damascus Prokar, with a high neckline, tailored bodice and a short train.
</item 2>

<item 3>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 3>

<item 4>
Elizabeth II
Elizabeth II (Elizabeth Alexandra Mary; born 21 April 1926) has been Queen of the United Kingdom, Canada, Australia, and New Zealand since 6 February 1952.
Additionally, she is Head of the Commonwealth and Queen of 12 countries that have become independent since her accession: Jamaica, Barbados, the Bahamas,
Grenada, Papua New Guinea, Solomon Islands, Tuvalu, Saint Lucia, Saint Vincent and the Grenadines, Belize, Antigua and Barbuda, and Saint Kitts and Nevis.
</item 4>

<item 5>
Elizabeth II
Elizabeth's only sibling, Princess Margaret, was born in 1930. The two princesses were educated at home under the supervision of their mother and their
governess, Marion Crawford. Lessons concentrated on history, language, literature and music. Crawford published a biography of Elizabeth and Margaret's
childhood years entitled The Little Princesses in 1950, much to the dismay of the royal family. The book describes Elizabeth's love of horses and dogs, her
orderliness, and her attitude of responsibility. Others echoed such observations: Winston Churchill described Elizabeth when she was two as "a character. She
has an air of authority and reflectiveness astonishing in an infant." Her cousin Margaret Rhodes described her as "a jolly little girl, but fundamentally
sensible and well-behaved".
</item 5>

<item 6>
Elizabeth II
Elizabeth's many historic visits and meetings include a state visit to the Republic of Ireland and reciprocal visits to and from the Pope. She has seen major
constitutional changes, such as devolution in the United Kingdom, Canadian patriation, and the decolonisation of Africa. She has also reigned through various
wars and conflicts involving many of her realms. She is the world's oldest reigning monarch as well as Britain's longest-lived. In 2015, she surpassed the reign
of her great-great-grandmother, Queen Victoria, to become the longest-reigning British head of state and the longest-reigning queen regnant in world history.
</item 6>

<item 7>
Elizabeth II
Despite the death of Queen Mary on 24 March, the coronation on 2 June 1953 went ahead as planned, as Mary had asked before she died. The ceremony in Westminster
Abbey, with the exception of the anointing and communion, was televised for the first time.[d] Elizabeth's coronation gown was embroidered on her instructions
with the floral emblems of Commonwealth countries: English Tudor rose; Scots thistle; Welsh leek; Irish shamrock; Australian wattle; Canadian maple leaf; New
Zealand silver fern; South African protea; lotus flowers for India and Ceylon; and Pakistan's wheat, cotton, and jute.
</item 7>

<item 8>
Buckingham Palace
Widowed in 1861, the grief-stricken Queen withdrew from public life and left Buckingham Palace to live at Windsor Castle, Balmoral Castle and Osborne House. For
many years the palace was seldom used, even neglected. In 1864, a note was found pinned to the fence of Buckingham Palace, saying: "These commanding premises to
be let or sold, in consequence of the late occupant's declining business." Eventually, public opinion forced the Queen to return to London, though even then she
preferred to live elsewhere whenever possible. Court functions were still held at Windsor Castle, presided over by the sombre Queen habitually dressed in
mourning black, while Buckingham Palace remained shuttered for most of the year.
</item 8>

<item 9>
Elizabeth II
Elizabeth gave birth to her first child, Prince Charles, on 14 November 1948. One month earlier, the King had issued letters patent allowing her children to use
the style and title of a royal prince or princess, to which they otherwise would not have been entitled as their father was no longer a royal prince. A second
child, Princess Anne, was born in 1950.
</item 9>

<item 10>
Elizabeth II
When her father died in February 1952, she became Head of the Commonwealth and queen regnant of seven independent Commonwealth countries: the United Kingdom,
Canada, Australia, New Zealand, South Africa, Pakistan, and Ceylon. She has reigned through major constitutional changes, such as devolution in the United
Kingdom, Canadian patriation, and the decolonisation of Africa. Between 1956 and 1992, the number of her realms varied as territories gained independence and
realms, including South Africa, Pakistan, and Ceylon (renamed Sri Lanka), became republics. Her many historic visits and meetings include a state visit to the
Republic of Ireland and visits to or from five popes. Significant events have included her coronation in 1953 and the celebrations of her Silver, Golden, and
Diamond Jubilees in 1977, 2002, and 2012 respectively. In 2017, she became the first British monarch to reach a Sapphire Jubilee. She is the longest - lived and
longest - reigning British monarch as well as the world's longest - reigning queen regnant and female head of state, the oldest and longest - reigning current
monarch and the longest - serving current head of state.
</item 10>
=== END ITEM id=b4ce933f30654fa3 ===

=== ITEM id=4f2b2b345afc0287 ===
Gold sentences and facts:
Sentence 0: The Handmaid's Tale is a 1985 dystopian novel by Canadian author Margaret Atwood. Set in a near - future New England, in a totalitarian, Christian theonomy that has overthrown the United States government, the novel explores themes of women in subjugation and the various means by which they gain individualism and independence. The novel's title echoes the component parts of Geoffrey Chaucer's The Canterbury Tales, which is a series of connected stories (``The Merchant's Tale '',`` The Parson's Tale'', etc.).
  Fact 0.0: The Handmaid's Tale is a 1985 dystopian novel by Canadian author Margaret Atwood.
  Fact 0.1: The Handmaid's Tale is set in a near-future New England.
  Fact 0.2: The Handmaid's Tale is set in a totalitarian, Christian theonomy that has overthrown the United States government.
  Fact 0.3: The Handmaid's Tale explores themes of women in subjugation.
  Fact 0.4: The Handmaid's Tale explores the various means by which women gain individualism and independence.
  Fact 0.5: The novel's title echoes the component parts of Geoffrey Chaucer's The Canterbury Tales.
  Fact 0.6: The Canterbury Tales is a series of connected stories.
  Fact 0.7: The Canterbury Tales includes 'The Merchant's Tale'.
  Fact 0.8: The Canterbury Tales includes 'The Parson's Tale'.
Sentence 1: The states of New England have a combined area of 71,991.8 square miles (186,458 km), making the region slightly larger than the state of Washington and larger than England. Maine alone constitutes nearly one - half of the total area of New England, yet is only the 39th - largest state, slightly smaller than Indiana. The remaining states are among the smallest in the U.S., including the smallest state -- Rhode Island.
  Fact 1.0: The states of New England have a combined area of 71,991.8 square miles (186,458 km).
  Fact 1.1: New England is slightly larger than the state of Washington.
  Fact 1.2: New England is larger than England.
  Fact 1.3: Maine alone constitutes nearly one-half of the total area of New England.
  Fact 1.4: Maine is only the 39th-largest state.
  Fact 1.5: Maine is slightly smaller than Indiana.
  Fact 1.6: The remaining New England states are among the smallest in the U.S.
  Fact 1.7: Rhode Island is the smallest state.

Retrieved items:
<item 1>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives
from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
</item 1>

<item 2>
The Handmaid's Tale (TV series)
In the near future, fertility rates collapse as a result of sexually transmitted diseases and environmental pollution. With this chaos in place, the
totalitarian, Christian theonomic government of ``Gilead ''establishes rule in the former United States in the aftermath of a civil war. Society is organized by
power - hungry leaders along a new, militarized, hierarchical regime of fanaticism and newly created social classes, in which women are brutally subjugated, and
by law are not allowed to work, own property, handle money, or read. Worldwide infertility has resulted in the conscription of the few remaining fertile women
in Gilead, called handmaids, according to an`` extremist interpretation'' of a Biblical account. They are assigned to the homes of the ruling elite, where they
must submit to ritualized rape with their male masters in order to become pregnant and bear children for those men and their wives.
</item 2>

<item 3>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood, originally published in 1985. It is set in a near - future New England, in a
totalitarian state resembling a theonomy, which has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name
derives from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, whom they serve.
</item 3>

<item 4>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Amanda Brugel Composer (s) Adam Taylor Country of origin
United States Original language (s) English No. of seasons No. of episodes 23 (list of episodes) Production Executive producer (s) Bruce Miller Warren
Littlefield Reed Morano Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Production location (s) Toronto, Ontario Hamilton,
Ontario Cambridge, Ontario Vaughan, Ontario Running time 47 -- 63 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White
Oak Pictures MGM Television Release Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present (present) External links Website
</item 4>

<item 5>
The Handmaid's Tale (TV series)
June Osborne, renamed Offred (Elisabeth Moss), is the Handmaid assigned to the home of the Gileadan Commander Fred Waterford (Joseph Fiennes) and his wife
Serena Joy (Yvonne Strahovski). Offred is subject to strict rules and constant scrutiny; an improper word or deed on her part can lead to brutal punishment.
Offred, who is named after her male master like all Handmaids, can remember the ``time before '', when she was married and had a daughter, a job, a bank
account, and her own name and identity, but all she can safely do now is follow the rules of Gilead in hopes that she can someday live free again and be
reunited with her daughter. The Waterfords, key players in the rise of Gilead, have their own conflicts with the realities of the society they have helped
create.
</item 5>

<item 6>
The Handmaid's Tale
The Handmaid's Tale is a 1985 dystopian novel by Canadian author Margaret Atwood. Set in a near - future New England, in a totalitarian, Christian theonomy that
has overthrown the United States government, the novel explores themes of women in subjugation and the various means by which they gain individualism and
independence. The novel's title echoes the component parts of Geoffrey Chaucer's The Canterbury Tales, which is a series of connected stories (``The Merchant's
Tale '',`` The Parson's Tale'', etc.).
</item 6>

<item 7>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives
from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, whom they serve.
</item 7>

<item 8>
The Handmaid's Tale
The Handmaid's Tale is set in the Republic of Gilead, a theonomic military dictatorship formed within the borders of what was formerly the United States of
America.
</item 8>

<item 9>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Composer (s) Adam Taylor Country of origin United States
Original language (s) English No. of seasons No. of episodes 10 (list of episodes) Production Executive producer (s) Bruce Miller Warren Littlefield Reed Morano
Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Location (s) Toronto, Ontario Hamilton, Ontario Cambridge, Ontario Running
time 47 -- 60 minutes Production company (s) MGM Television White Oak Pictures The Littlefield Company Daniel Wilson Productions, Inc. Release Original network
Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present External links Website www.hulu.com/the-handmaids-tale
</item 9>

<item 10>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel is based around the journey of the handmaid Offred, an emphasis on
the possessive form ``of Fred, ''as handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
</item 10>
=== END ITEM id=4f2b2b345afc0287 ===
