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

=== ITEM id=d0e127e798b6a7da ===
Gold sentences and facts:
Sentence 0: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 0.0: In the American League, the New York Yankees have played in 40 World Series and won 27.
  Fact 0.1: In the American League, the Philadelphia / Kansas City / Oakland Athletics have played in 14 World Series and won 9.
  Fact 0.2: In the American League, the Boston Red Sox have played in 12 World Series and won 8, including the first World Series.
  Fact 0.3: In the National League, the St. Louis Cardinals have appeared in 19 World Series and won 11.
  Fact 0.4: In the National League, the New York / San Francisco Giants have played in 20 World Series and won 8.
  Fact 0.5: In the National League, the Brooklyn / Los Angeles Dodgers have appeared in 19 World Series and won 6.
  Fact 0.6: In the National League, the Cincinnati Reds have appeared in 9 World Series and won 5.
Sentence 1: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 1.0: MVP voting takes place before the postseason.
  Fact 1.1: MVP results are not announced until after the World Series.
  Fact 1.2: The BBWAA began polling three writers in each league city in 1938.
  Fact 1.3: The BBWAA reduced the number of writers polled to two per league city in 1961.
  Fact 1.4: The BBWAA does not offer a clear-cut definition of what 'most valuable' means.
  Fact 1.5: The BBWAA leaves the judgment of what 'most valuable' means to the individual voters.
Sentence 2: Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks, Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
  Fact 2.0: Other legendary home run hitters include Jimmie Foxx.
  Fact 2.1: Other legendary home run hitters include Mel Ott.
  Fact 2.2: Other legendary home run hitters include Ted Williams.
  Fact 2.3: Other legendary home run hitters include Mickey Mantle.
  Fact 2.4: Other legendary home run hitters include Reggie Jackson.
  Fact 2.5: Other legendary home run hitters include Harmon Killebrew.
  Fact 2.6: Other legendary home run hitters include Ernie Banks.
  Fact 2.7: Other legendary home run hitters include Mike Schmidt.
  Fact 2.8: Other legendary home run hitters include Dave Kingman.
  Fact 2.9: Other legendary home run hitters include Sammy Sosa.
  Fact 2.10: Other legendary home run hitters include Ken Griffey, Jr.
  Fact 2.11: Other legendary home run hitters include Eddie Mathews.
  Fact 2.12: Mickey Mantle mythically hit 'the longest home run ever' on September 10, 1960.
  Fact 2.13: Mickey Mantle's mythical home run was at an estimated distance of 643 feet (196 m).
  Fact 2.14: The 643-foot distance of Mickey Mantle's home run was measured after the ball stopped rolling.
  Fact 2.15: Sammy Sosa hit 60 or more home runs in a season 3 times.
  Fact 2.16: In 1987, Joey Meyer of the Denver Zephyrs hit the longest verifiable home run in professional baseball history.
  Fact 2.17: Joey Meyer's home run was measured at a distance of 582 feet (177 m).
  Fact 2.18: Joey Meyer's home run was hit inside Denver's Mile High Stadium.
  Fact 2.19: Major League Baseball's longest verifiable home run distance is about 575 feet (175 m).
  Fact 2.20: The 575-foot home run was hit by Babe Ruth.
  Fact 2.21: Babe Ruth's 575-foot home run was hit to straightaway center field at Tiger Stadium.
  Fact 2.22: Tiger Stadium was then called Navin Field and was before the double-deck.
  Fact 2.23: Babe Ruth's 575-foot home run landed nearly across the intersection of Trumbull and Cherry.
Sentence 3: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 3.0: The New York Yankees are an American professional baseball team based in the Bronx, a borough of New York City.
  Fact 3.1: The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 3.2: The Yankees are one of two major league clubs based in New York City.
  Fact 3.3: The other New York City major league club is the National League (NL)'s New York Mets.
  Fact 3.4: In the season, the club began play in the AL as the Baltimore Orioles.
  Fact 3.5: The early Baltimore Orioles were not related to the modern Baltimore Orioles.
  Fact 3.6: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 3.7: Frank Farrell and Bill Devery moved the franchise to New York City.
  Fact 3.8: Frank Farrell and Bill Devery renamed the club the New York Highlanders.
  Fact 3.9: The Highlanders were officially renamed the Yankees.

Retrieved items:
<item 1>
Derek Jeter
310 Hits 3,465 Home runs 260 Runs batted in 1,311 Teams New York Yankees (1995 -- 2014) Career highlights and awards 14 × All - Star (1998 -- 2002, 2004, 2006
-- 2012, 2014) 5 × World Series champion (1996, 1998 -- 2000, 2009) World Series MVP (2000) AL Rookie of the Year (1996) 5 × Gold Glove Award (2004 -- 2006,
2009 -- 2010) 5 × Silver Slugger Award (2006 -- 2009, 2012) 2 × AL Hank Aaron Award (2006, 2009) Roberto Clemente Award (2009) New York Yankees No. 2 retired
New York Yankees captain (2003 -- 2014)
</item 1>

<item 2>
Mike Trout
He started his professional career in 2009 playing for the Arizona Angels of the rookie - level Arizona League, hitting. 360 with a. 418 OBP and. 506 SLG with
one home run, 25 runs batted in (RBIs), and 13 stolen bases in 187 plate appearances over 39 games. He was beaten out in being named AZL Most Valuable Player by
Cody Decker. He finished the season playing for the Cedar Rapids Kernels of the Class A Midwest League, hitting. 267 over 20 plate appearances in five games.
</item 2>

<item 3>
Jorge Posada
Jorge Rafael Posada Villeta (born August 17, 1971) is a Puerto Rican former professional baseball catcher who played 17 seasons in Major League Baseball (MLB)
for the New York Yankees. Posada produced strong offensive numbers for his position, recording a .273 batting average, 275 home runs, and 1,065 runs batted in
(RBIs) during his career. A switch hitter, Posada was a five-time All-Star, won five Silver Slugger Awards, and was on the roster for four World Series
championship teams.
</item 3>

<item 4>
Chicago Cubs
In 1984, each league had two divisions, East and West. The divisional winners met in a best-of-5 series to advance to the World Series, in a "2–3" format, first
two games were played at the home of the team who did not have home field advantage. Then the last three games were played at the home of the team, with home
field advantage. Thus the first two games were played at Wrigley Field and the next three at the home of their opponents, San Diego. A common and unfounded myth
is that since Wrigley Field did not have lights at that time the National League decided to give the home field advantage to the winner of the NL West. In fact,
home field advantage had rotated between the winners of the East and West since 1969 when the league expanded. In even numbered years, the NL West had home
field advantage. In odd numbered years, the NL East had home field advantage. Since the NL East winners had had home field advantage in 1983, the NL West
winners were entitled to it.
</item 4>

<item 5>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 5>

<item 6>
List of current Major League Baseball stadiums
The newest Major League Baseball (MLB) ballpark is SunTrust Park in Cumberland, Georgia, home of the Atlanta Braves, which opened for the 2017 season. Fenway
Park in Boston, home of the Boston Red Sox, is the oldest, having opened in 1912.
</item 6>

<item 7>
2016 Major League Baseball All-Star Game
The 2016 Major League Baseball All - Star Game was the 87th edition of the Major League Baseball All - Star Game. The game was hosted by the San Diego Padres
and was played at Petco Park on July 12, 2016. It was televised nationally on Fox. The American League All - Stars defeated the National League All - Stars by a
score of 4 -- 2 to win home field advantage for the 2016 World Series (which went to the Cleveland Indians). This was also the last time home - field advantage
for the World Series was determined by the outcome of the All - Star Game.
</item 7>

<item 8>
1999 Major League Baseball draft
Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring,
Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe
Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University
of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern
California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett
Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds
Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor
University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville,
</item 8>

<item 9>
List of Major League Baseball career strikeouts by batters leaders
Reggie Jackson holds the record for the most career strikeouts by a batter with 2,597. Jim Thome (2,548), Adam Dunn (2,379), Sammy Sosa (2,306), Alex Rodriguez
(2,287) and Andres Galarraga (2,003) are the only other hitters to strikeout over 2,000 times.
</item 9>

<item 10>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 10>

<item 11>
Major League Baseball schedule
The Major League Baseball (MLB) season schedule consists of 162 games for each of the 30 teams in the American League (AL) and National League (NL), played over
approximately six months -- a total of 2,430 games, plus the postseason. The regular season runs from late March / early April to late September / early
October, followed by the postseason which can run to early November. The season begins with the official Opening Day, and, as of 2018, runs 261⁄2 weeks through
the last Sunday of September or first Sunday of October. One or more International Opener games may be scheduled outside the United States before the official
Opening Day. It is possible for a given team to play a maximum of 20 games in the postseason in a given year, provided the team is a wild card and advances to
each of the Division Series, Championship Series, and World Series with each series going the distance (5 games in the Division Series, 7 games in the League
Championship Series / World Series).
</item 11>

<item 12>
Baseball in Japan
The first Japanese professional league was formed in 1936, and by 1950 had grown big enough to divide into two leagues, known as Nippon Professional Baseball
(NPB). (It is called Puro Yakyū (プロ野球), which simply is a translation of professional baseball.) The Central League included the established teams, and the
Pacific League was made up of new teams and players. The Pacific League uses the designated hitter style of play. The pro baseball season is eight months long
with games beginning in April. Teams play 144 games (as compared to the 162 games of the American major league teams), followed by a playoff system, culminating
in a championship held in October, known as the Japan Series.
</item 12>

<item 13>
Exhibition game
Several MLB teams used to play regular exhibition games during the year against nearby teams in the other major league, but regular-season interleague play has
made such games unnecessary. The two Canadian MLB teams, the Toronto Blue Jays of the American League and the Montreal Expos of the National League, met
annually to play the Pearson Cup exhibition game; this tradition ended when the Expos moved to Washington DC for the 2005 season. Similarly, the New York
Yankees played in the Mayor's Trophy Game against various local rivals from 1946 to 1983.
</item 13>

<item 14>
Tom Brady
Brady has been honored with four Super Bowl MVP awards (Super Bowl XXXVI, XXXVIII, XLIX, and LI), the most ever by a single player, has won two league MVP
awards (2007 and 2010), has been selected to 12 Pro Bowls, and has led his team to more division titles (14) than any other quarterback in NFL history. As of
the end of the 2016 season, Brady is fourth all - time in career passing yards, fourth in career touchdown passes, and third in career passer rating. His career
postseason record is 25 -- 9, winning more playoff games than any other quarterback, and he has appeared in more playoff games than any player at any position.
Brady has never had a losing season as a starting quarterback in the NFL. His combined regular - season and postseason wins are also the most of any quarterback
in NFL history. Because of his accomplishments and accolades, many analysts and sportswriters consider Brady to be among the greatest quarterbacks of all time.
Due to his late draft selection, Brady is considered to be the biggest ``steal ''in the history of the NFL Draft.
</item 14>

<item 15>
Chicago Cubs
Near the end of the first decade of the double-Bills' guidance, the Cubs won the NL pennant in 1929 and then achieved the unusual feat of winning a pennant
every three years, following up the 1929 flag with league titles in 1932, 1935, and 1938. Unfortunately, their success did not extend to the Fall Classic, as
they fell to their AL rivals each time. The '32 series against the Yankees featured Babe Ruth's "called shot" at Wrigley Field in Game 3. There were some
historic moments for the Cubs as well; In 1930, Hack Wilson, one of the top home run hitters in the game, had one of the most impressive seasons in MLB history,
hitting 56 home runs and establishing the current runs-batted-in record of 191. That 1930 club, which boasted six eventual Hall of Famers (Wilson, Gabby
Hartnett, Rogers Hornsby, George "High Pockets" Kelly, Kiki Cuyler and manager Joe McCarthy) established the current team batting average record of .309.
</item 15>

<item 16>
Fernando Tatís
Tatís had the best season of his career in 1999 with the St. Louis Cardinals. He hit 34 home runs with 107 RBIs and 21 stolen bases, with a. 298 batting
average. On April 23, 1999, Tatís made baseball history when he hit two grand slams in one inning. As of 2017, he is still the only batter in MLB history to
accomplish this. Tatís hit both of his grand slams against the pitcher Chan Ho Park of the Los Angeles Dodgers. With his home run feat, Tatís also set a Major
League record with eight runs batted in during a single inning.
</item 16>

<item 17>
Montreal Expos
Immediately after the minor league Triple - A Montreal Royals folded in 1960, political leaders in Montreal sought an MLB franchise, and when the National
League evaluated expansion candidates for the 1969 season, it awarded a team to Montreal. Named after the Expo 67 World's Fair, the Expos originally played at
Jarry Park Stadium before moving to Olympic Stadium in 1977. The Expos failed to post a winning record in any of their first ten seasons. The team won its only
division title in the strike - shortened 1981 season, but lost the 1981 National League Championship Series (NLCS) to the Los Angeles Dodgers. The team was sold
in 1991 by its majority, founding owner, Charles Bronfman, to a consortium headed by Claude Brochu. Felipe Alou was promoted to the team's field manager in
1992, becoming MLB's first Dominican - born manager. He led the team to four winning seasons, including 1994, where the Expos had the best record in baseball
before a players' strike ended the season. Alou became the Expos leader in games managed (1409).
</item 17>

<item 18>
Home run
Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run
ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks,
Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver
Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside
Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field
at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
</item 18>

<item 19>
Baseball at the 1984 Summer Olympics
Baseball at the 1984 Summer Olympics was a demonstration sport. Although single exhibition games had been played in conjunction with five previous Olympics, it
was the first time that the sport was officially included in the program, and also the first time that the sport was played in Olympics held in the United
States. Eight teams competed in Los Angeles, California in the tournament. Games were held at Dodger Stadium. Cuba, after winning the gold medal at the 1983 Pan
American Games, was to participate, but did not as a result of the Soviet-led boycott.
</item 19>

<item 20>
List of Major League Baseball career on-base percentage leaders
Barry Bonds led the National League (NL) in ten seasons, a NL record. Williams also posted the then - highest single - season on - base percentage of. 5528 in
1941, a record that stood for 61 years until Bonds broke it with a. 5817 OBP in 2002. Bonds broke his own record in 2004, setting the current single - season
mark of. 6094.
</item 20>

<item 21>
Jacoby Ellsbury
Jacoby Ellsbury Ellsbury with the Yankees in 2014 New York Yankees -- No. 22 Center fielder Born: (1983 - 09 - 11) September 11, 1983 (age 34) Madras, Oregon
Bats: Left Throws: Left MLB debut June 30, 2007, for the Boston Red Sox MLB statistics (through 2017 season) Batting average. 284 Home runs 104 Runs batted in
512 Stolen bases 343 Teams Boston Red Sox (2007 -- 2013) New York Yankees (2014 -- 2017) Career highlights and awards 2 × World Series champion (2007, 2013) All
- Star (2011) Gold Glove Award (2011) Silver Slugger Award (2011) AL Comeback Player of the Year (2011) 3 × AL stolen base leader (2008, 2009, 2013) 30 -- 30
club (2011)
</item 21>

<item 22>
Batting average
Ty Cobb holds the record for highest career batting average with. 366, 9 points higher than Rogers Hornsby who has the second highest average in history at.
358. The record for lowest career batting average for a player with more than 2,500 at - bats belongs to Bill Bergen, a catcher who played from 1901 to 1911 and
recorded a. 170 average in 3,028 career at - bats. The modern - era record for highest batting average for a season is held by Napoleon Lajoie, who hit. 426 in
1901, the first year of play for the American League. The modern - era record for lowest batting average for a player that qualified for the batting title is
held by Rob Deer, who hit. 179 in 1991. While finishing six plate appearances short of qualifying for the batting title, Adam Dunn of the Chicago White Sox hit.
159 for the 2011 season, twenty points (and 11.2%) lower than the record. The highest batting average for a rookie was. 408 in 1911 by Shoeless Joe Jackson.
</item 22>

<item 23>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 23>

<item 24>
Hart Memorial Trophy
Wayne Gretzky won the award a record nine times during his career, eight consecutively. He has been named MVP more times than any other player in the history of
the other three North American major professional leagues (Major League Baseball (MLB), National Basketball Association, and National Football League). Barry
Bonds is second, having won the MVP award seven times in the MLB. Gretzky and his Edmonton Oilers teammate Mark Messier are the only players to win the Hart
Trophy with more than one team.
</item 24>

<item 25>
New York Yankees
The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball
(MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National
League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell
and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders
were officially renamed the Yankees in .
</item 25>

<item 26>
Buster Posey
308 Hits 1,160 Home runs 128 Runs batted in 594 Teams San Francisco Giants (2009 -- present) Career highlights and awards 5 × All - Star (2012, 2013, 2015 --
2017) 3 × World Series champion (2010, 2012, 2014) NL MVP (2012) NL Rookie of the Year (2010) 3 × Silver Slugger Award (2012, 2014, 2015) Gold Glove Award
(2016) NL Hank Aaron Award (2012) NL Comeback Player of the Year (2012) NL batting champion (2012) Golden Spikes Award (2008) Dick Howser Trophy (2008) Medals
(hide) Men's baseball Representing United States World Baseball Classic 2017 Los Angeles Team
</item 26>

<item 27>
Major League Baseball draft
The first amateur draft was held in 1965. Unlike most sports drafts, the first - year player draft is held mid-season, in June. Another distinguishing feature
of this draft in comparison with those of other North American major professional sports leagues is its sheer size: under the current collective bargaining
agreement the draft lasts 40 rounds, plus compensatory picks. In contrast, the NFL draft lasts for seven rounds (a maximum of 256 selections), the NHL entry
draft lasts seven rounds and roughly 215 picks, and the NBA draft lasts for only two rounds (60 selections).
</item 27>

<item 28>
Chicago Cubs
In 1935 the Cubs claimed the pennant in thrilling fashion, winning a record 21 games in a row in September. The '38 club saw Dizzy Dean lead the team's pitching
staff and provided a historic moment when they won a crucial late-season game at Wrigley Field over the Pittsburgh Pirates with a walk-off home run by Gabby
Hartnett, which became known in baseball lore as "The Homer in the Gloamin'".
</item 28>

<item 29>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 29>

<item 30>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series was played between October
24 and November 1. It was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL) champion
Houston Astros. It was sponsored by the internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 30>

<item 31>
No-hitter
There have been two postseason no - hitters in MLB history, one by a pitcher from each league. For the AL, on October 8, 1956, Don Larsen of the New York
Yankees threw a perfect game in Game 5 of that year's World Series against the Brooklyn Dodgers. The feat had nearly been accomplished nine years earlier by the
Yankees' Bill Bevens, who came within one out of a no - hitter (though not a perfect game) against the Brooklyn Dodgers in Game 4 of the 1947 World Series, only
to lose the game on a pinch - hit double by Cookie Lavagetto. There have been other one - hitters in the World Series, with the lone hit coming earlier in the
game than in Bevens' effort. On October 6, 2010, Roy Halladay of the Philadelphia Phillies, in the first postseason appearance of his career, threw the second
no - hitter in postseason history, and first in the NL, in Game 1 of the Phillies' NLDS against the Cincinnati Reds.
</item 31>

<item 32>
Chicago Cubs
The 1989 film Back to the Future Part II depicts the Chicago Cubs defeating a baseball team from Miami in the 2015 World Series, ending the longest championship
drought in all four of the major North American professional sports leagues. In 2015, the Miami Marlins failed to make the playoffs and were able to make it to
the 2015 National League Wild Card round and move on to the 2015 National League Championship Series by October 21, 2015, the date where protagonist Marty McFly
traveled to the future in the film. However, it was on October 21 that the Cubs were swept by the New York Mets in the NLCS.
</item 32>

<item 33>
Miguel Cabrera
José Miguel Cabrera Torres (born April 18, 1983), commonly known as Miguel Cabrera and nicknamed "Miggy", is a Venezuelan professional baseball player. He is
the first baseman for the Detroit Tigers of Major League Baseball (MLB). Since his debut in 2003 he has been a two-time American League (AL) Most Valuable
Player (MVP) award winner, a four-time AL batting champion, and an 11-time MLB All-Star. He has played at first and third base for most of his major league
career, but primarily played left and right field before 2006. He claimed the 17th MLB Triple Crown in 2012, the first to do so in 45 seasons.
</item 33>

<item 34>
Winning streak
The longest winning streak in Major League Baseball that does not include a tie is 22 games, achieved by the Cleveland Indians in 2017, which is also the
longest winning streak in the American League. The National League record for consecutive wins without a tie is 21 games, by the 1935 Chicago Cubs.
</item 34>

<item 35>
Little League Baseball
1971: The aluminum baseball bat is first used. It was partly developed by Little League Baseball. Lloyd McClendon of Gary, Indiana, dominates the Little League
World Series, hitting five home runs in five at - bats. He later played in the Major Leagues and become the first Little League graduate to manage an MLB club
with the Pittsburgh Pirates.
</item 35>

<item 36>
Tom Brady
Over his career, Brady has won two league MVP awards, five Super Bowls, and four Super Bowl MVP Awards. A 12 - time Pro Bowler, Brady has also twice led the NFL
in passing yardage. As of November 2017, he currently owns the third - highest career passer rating (97.9) among quarterbacks with at least 1,500 career passing
attempts. He has thrown for more passing yards and touchdowns than any quarterback in NFL postseason history; he also has won more playoff games than any other
quarterback. As a result of his highly successful career, Brady is rated among the greatest quarterbacks of all time.
</item 36>

<item 37>
Jackie Robinson
Robinson had an exceptional 10 - year MLB career. He was the recipient of the inaugural MLB Rookie of the Year Award in 1947, was an All - Star for six
consecutive seasons from 1949 through 1954, and won the National League Most Valuable Player Award in 1949 -- the first black player so honored. Robinson played
in six World Series and contributed to the Dodgers' 1955 World Series championship.
</item 37>

<item 38>
1922 World Series
In the 1922 World Series, the New York Giants defeated the New York Yankees in five games (four games to none with one tie; starting this year the World Series
was again best-of-seven). By now, the term "World Series" was being used frequently, as opposed to "World's Series". As with the 1921 World Series, every game
was played at the Polo Grounds because it housed both teams, with the home team alternating; it was also the Yankees' final season at the Polo Grounds, as they
would move into the then-under construction Yankee Stadium for the 1923 season, which ended in them winning the rematch.
</item 38>

<item 39>
List of Major League Baseball single-game hits leaders
43 different players have recorded at least six hits in an extra-inning Major League Baseball (MLB) game to date. Only Jimmie Foxx has accomplished the feat
more than once in his career and no player has ever amassed more than nine hits in a game, with Johnny Burnett holding that distinction. Kirby Puckett is the
only player to collect six hits in both a nine - inning and an extra-inning game.
</item 39>

<item 40>
List of National Basketball Association longest winning streaks
This is a list of the longest winning streaks in National Basketball Association (NBA) history. The list includes streaks that started at the end of one season
and carried over into the following season. There are two lists, streaks that consist entirely of regular - season games and streaks made up of playoff games
only. The Los Angeles Lakers hold the record for the longest winning streak in NBA history. They won 33 straight games in the 1971 -- 72 season, compiling a
season - best 69 -- 13 record and went on to win the NBA Finals. In the 2016 -- 17 season, the Golden State Warriors posted a season - best 67 -- 15 regular -
season record and began the 2017 playoffs with a 15 game win - streak, the most consecutive wins in NBA playoff history. They went on to win the NBA
Championship with a 16 -- 1 (. 941 winning percentage) record, the best playoff record in NBA history.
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
Chicago Cubs
On October 1, 1932, in game three of the World Series between the Cubs and the New York Yankees, Babe Ruth allegedly stepped to the plate, pointed his finger to
Wrigley Field's center field bleachers and hit a long home run to center. There is speculation as to whether the "facts" surrounding the story are true or not,
but nevertheless Ruth did help the Yankees secure a World Series win that year and the home run accounted for his 15th and last home run in the post season
before he retired in 1935.
</item 42>

<item 43>
Tony Peña
410 Teams As player Pittsburgh Pirates (1980 -- 1986) St. Louis Cardinals (1987 -- 1989) Boston Red Sox (1990 -- 1993) Cleveland Indians (1994 -- 1996) Chicago
White Sox (1997) Houston Astros (1997) As manager Kansas City Royals (2002 -- 2005) As coach New York Yankees (2006 -- 2017) Career highlights and awards 5 ×
All - Star (1982, 1984 -- 1986, 1989) World Series champion (2009) 4 × Gold Glove Award (1983 -- 1985, 1991) AL Manager of the Year (2003) Member of the
Caribbean Baseball Hall of Fame Induction 2016
</item 43>

<item 44>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26, with a tie in - between the 14th and 15th win. The record for the
longest winning streak by an American League team is held by the 2017 Cleveland Indians at 22. The Chicago Cubs franchise has won 21 games twice, once in 1880
when they were the Chicago White Stockings and once in 1935.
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
50 home run club
In Major League Baseball (MLB), the 50 home run club is the group of batters who have hit 50 or more home runs in a single season. Babe Ruth was the first to
achieve this, doing so in 1920. By reaching the milestone, he also became the first player to hit 30 and then 40 home runs in a single - season, breaking his
own record of 29 from the 1919 season. Ruth subsequently became the first player to reach the 50 home run club on four occasions, repeating the achievement in
1921, 1927 and 1928. He remained the only player to accomplish this until Mark McGwire and Sammy Sosa matched his feat in 1999 and 2001, respectively, thus
becoming the only players to achieve four consecutive 50 home run seasons. Barry Bonds hit the most home runs to join the club, collecting 73 in 2001. The most
recent player to reach the milestone is Giancarlo Stanton.
</item 46>

<item 47>
Jackie Robinson
In 1997, MLB retired his uniform number 42 across all major league teams; he was the first pro athlete in any sport to be so honored. MLB also adopted a new
annual tradition, ``Jackie Robinson Day '', for the first time on April 15, 2004, on which every player on every team wears No. 42.
</item 47>

<item 48>
Official game (baseball)
Since most professional baseball games are nine innings long, the fifth inning is used as the threshold for an official game. If the visiting team is leading,
or the game is tied, the end of the fifth inning marks this point. If the home team (which bats last) is already ahead in the score, and theoretically would not
need its half of the fifth inning, then 41⁄2 innings (i.e., the middle of the fifth) is considered an official game. The game is also considered official if the
home team scores to take the lead in the bottom of the fifth inning, since the game would end immediately if the same thing happened in the ninth.
</item 48>

<item 49>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 49>

<item 50>
2016 NCAA Division I Baseball Tournament
With each team winning a game in the championship series to force a winner - take - all Game 3, the tournament reached the maximum of 17 games for the first
time since 2003 when the finals expanded to best - of - three format (as opposed to a single, winner - take - all championship game). Coastal Carolina won the
deciding game, 4 - 3, becoming the first team since 1956 to win the title in its first CWS appearance. Coastal Carolina won six elimination games in NCAA
post-season play -- one in a Regional, three in the CWS double - elimination bracket, and two in the Championship Series. The runner - up, Arizona, won six
elimination games -- three in a Regional and three in the CWS double - elimination bracket, but lost their 7th, the last game of the Championship Series.
</item 50>

<item 51>
Houston Astros
The Astros clinched their first division title as a member of the American League West division, and first division title overall since 2001. They also became
the first team in Major League history to win three different divisions, the National League West in 1980 and 1986, the National League Central from 1997 --
1999 and 2001, and now the American League West in 2017. On September 29, the Astros won their 100th game of the season, the second time the Astros finished a
season with over 100 wins (the other time was in 1998). They finished 101 -- 61 (with a 21 - game lead in the division), and faced the Red Sox in the second
round of the AL playoffs. The Astros defeated the Red Sox three games to one, and advanced to the American League Championship Series against the New York
Yankees. The Astros won the ALCS four games to three, and advanced to the World Series to play against the Los Angeles Dodgers. The Astros defeated the Dodgers
in the deciding seventh game of the World Series, winning the first championship in franchise history.
</item 51>

<item 52>
Ichiro Suzuki
Between his major league career in both Japan and the United States, Ichiro has the most hits by any player in top - tier professional leagues. He also has
recorded the most hits of all Japanese born players in MLB history.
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
New York Yankees
During the off - season, the Yankees retooled their roster with several star free agent acquisitions, including CC Sabathia, Mark Teixeira, and A.J. Burnett. At
the beginning of the 2009 season, the Yankees opened the new Yankee Stadium, located just a block north on River Avenue from their former home. The Yankees set
a major league record by playing error - free ball for 18 consecutive games from May 14 to June 1, 2009. The Yankees finished first in the AL East. In the ALDS
they defeated the Twins in a sweep before moving on to the ALCS where the Yankees defeated Angels in six games. They defeated the defending champions, the
Philadelphia Phillies, in Game 6 of the World Series 7 -- 3, to take the series 4 -- 2, their 27th World Series title.
</item 54>

<item 55>
Curtis Granderson
Curtis Granderson Granderson with the Toronto Blue Jays in 2018 Toronto Blue Jays -- No. 18 Outfielder Born: (1981 - 03 - 16) March 16, 1981 (age 37) Blue
Island, Illinois Bats: Left Throws: Right MLB debut September 13, 2004, for the Detroit Tigers MLB statistics (through July 7, 2018) Batting average. 252 Hits
1,711 Home runs 328 Runs batted in 893 Runs 1,145 Stolen bases 152 Teams Detroit Tigers (2004 -- 2009) New York Yankees (2010 -- 2013) New York Mets (2014 --
2017) Los Angeles Dodgers (2017) Toronto Blue Jays (2018 -- present) Career highlights and awards 3 × All - Star (2009, 2011, 2012) Silver Slugger Award (2011)
AL RBI leader (2011) Roberto Clemente Award (2016) 2 × Marvin Miller Man of the Year Award (2009, 2016)
</item 55>

<item 56>
Barry Bonds
298 Home runs 762 Hits 2,935 Runs batted in 1,996 Stolen bases 514 Teams Pittsburgh Pirates (1986 -- 1992) San Francisco Giants (1993 -- 2007) Career highlights
and awards 14 × All - Star (1990, 1992 -- 1998, 2000 -- 2004, 2007) 7 × NL MVP (1990, 1992, 1993, 2001 -- 2004) 8 × Gold Glove Award (1990 -- 1994, 1996 --
1998) 12 × Silver Slugger Award (1990 -- 1994, 1996, 1997, 2000 -- 2004) 3 × NL Hank Aaron Award (2001, 2002, 2004) 2 × NL batting champion (2002, 2004) 2 × NL
home run leader (1993, 2001) NL RBI leader (1993) MLB records 762 career home runs 73 home runs in a season 2,558 career walks 688 career intentional walks
</item 56>

<item 57>
Little League World Series
The Little League Baseball World Series is an annual baseball tournament in the eastern United States for children aged 11 to 13 years old. Originally called
the National Little League Tournament, it was later renamed for the World Series in Major League Baseball. The Series was first held 70 years ago in 1947 and is
held every August in South Williamsport, Pennsylvania. (Although the postal address of the organization is in Williamsport, the Series itself is played at
Howard J. Lamade Stadium and Volunteer Stadium at the Little League headquarters complex in South Williamsport.)
</item 57>

<item 58>
Cleveland Indians
The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club
of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in
Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along
with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all
30 current Major League teams.
</item 58>

<item 59>
Willie Mays
Mays won two National League (NL) Most Valuable Player (MVP) awards, ended his career with 660 home runs - third at the time of his retirement and currently
fifth all - time - and won a record - tying 12 Gold Glove awards beginning in 1957, when the award was introduced.
</item 59>

<item 60>
List of Major League Baseball career hits leaders
Pete Rose holds the Major League record for most career hits, with 4,256. Rose and Ty Cobb are the only players with 4,000 career hits. George Davis was the
first switch hitter to collect 2,000 hits, doing so during the 1902 season. Ichiro Suzuki is the current active leader.
</item 60>

<item 61>
NBA Most Valuable Player Award
The National Basketball Association Most Valuable Player (MVP) is an annual National Basketball Association (NBA) award given since the 1955 -- 56 season to the
best performing player of the regular season. The winner receives the Maurice Podoloff Trophy, which is named in honor of the first commissioner (then
president) of the NBA, who served from 1946 until 1963. Until the 1979 -- 80 season, the MVP was selected by a vote of NBA players. Since the 1980 -- 81 season,
the award is decided by a panel of sportswriters and broadcasters throughout the United States and Canada, each of whom casts a vote for first to fifth place
selections. Each first - place vote is worth 10 points; each second - place vote is worth seven; each third - place vote is worth five, fourth - place is worth
three and fifth - place is worth one. Starting from 2010, one ballot was cast by fans through online voting. The player with the highest point total wins the
award. As of June 2017, the current holder of the award is Russell Westbrook of the Oklahoma City Thunder.
</item 61>

<item 62>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26 wins. The second - longest winning streak is 22 by the 2017
Cleveland Indians, which is still ongoing and the American League record. The Chicago Cubs franchise has won 21 games twice, once in 1880 when they were the
Chicago White Stockings and once in 1935.
</item 62>

<item 63>
List of milestone home runs by Barry Bonds
In baseball, the home run is one of the most popular aspects of the game. Thus, the career record for home runs is among the most important and respected
records in baseball. The road to this record has been closely followed and each additional home run Bonds hits extends the current record further. On August 7,
2007, Barry Bonds became the major leagues' career home run champion by hitting his 756th career home run, which surpassed Hank Aaron's total. the ball was
caught by Pistolay.
</item 63>

<item 64>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 64>

<item 65>
2017 American League Championship Series
The Yankees upset the heavily - favored Cleveland Indians 3 -- 2 in the ALDS to advance. This is the Yankees' 16th appearance in the ALCS, and their second as a
Wild Card. Their last ALCS appearance came in the 2012 American League Championship Series where they got swept by the Detroit Tigers. They had won in eleven of
their previous fifteen appearances. This is the sixth straight year in which an AL East team has made it to the ALCS.
</item 65>

<item 66>
List of Major League Baseball single-game home run leaders
Writers of Sporting News described hitting four home runs in a single Major League Baseball (MLB) game as ``baseball's greatest single - game accomplishment ''.
Eighteen players have accomplished the feat to date, the most recent being J.D. Martinez of the Arizona Diamondbacks on September 4, 2017 against the Los
Angeles Dodgers. No player has done this more than once in his career and no player has ever hit more than four in a game. Bobby Lowe was the first to hit four
home runs in a single game, doing so on May 30, 1894. Fans were reportedly so excited that they threw $160 in silver coins ($4,400 today) onto the field after
his fourth home run.
</item 66>

<item 67>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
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
Chicago Cubs
In June, 1998 Sammy Sosa exploded into the pursuit of Roger Maris' home run record. Sosa had 13 home runs entering the month, representing less than half of
Mark McGwire's total. Sosa had his first of four multi-home run games that month on June 1, and went on to break Rudy York's record with 20 home runs in the
month, a record that still stands. By the end of his historic month, the outfielder's 33 home runs tied him with Ken Griffey, Jr. and left him only four behind
McGwire's 37. Sosa finished with 66 and won the NL MVP Award.
</item 69>

<item 70>
Major League Baseball Most Valuable Player Award
MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each
league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means,
instead leaving the judgment to the individual voters.
</item 70>

<item 71>
2002 World Series
The 2002 World Series was the championship series of Major League Baseball (MLB)'s 2002 season. The 98th edition of the World Series, it was a best - of - seven
playoff between the American League (AL) champion Anaheim Angels and the National League (NL) champion San Francisco Giants; the Angels defeated the Giants,
four games to three, to win their first World Series championship. The series was played from October 19 -- 27, 2002, at Pacific Bell Park in San Francisco and
Edison International Field of Anaheim in Anaheim.
</item 71>

<item 72>
Roberto Clemente
317 Hits 3,000 Home runs 240 Runs batted in 1,305 Teams Pittsburgh Pirates (1955 -- 1972) Career highlights and awards 15 × All - Star (1960 -- 1967, 1969 --
1972) 2 × World Series champion (1960, 1971) NL MVP (1966) World Series MVP (1971) 12 × Gold Glove Award (1961 -- 1972) 4 × NL batting champion (1961, 1964,
1965, 1967) Pittsburgh Pirates # 21 retired Member of the National Baseball Hall of Fame Induction 1973 Vote 92.7% (first ballot)
</item 72>

<item 73>
2017 World Series
The 2017 World Series was the championship series of Major League Baseball's (MLB) 2017 season. The 113th edition of the World Series, it was played between
October 24 and November 1. The series was a best - of - seven playoff between the National League (NL) champion Los Angeles Dodgers and the American League (AL)
champion Houston Astros. It was sponsored by the Internet television service YouTube TV and officially known as the World Series presented by YouTube TV.
</item 73>

<item 74>
MLB The Show 18
MLB The Show 18 is a baseball video game by SIE San Diego Studio and published by Sony Interactive Entertainment, based on Major League Baseball (MLB). It is
the thirteenth entry of the MLB: The Show franchise, and was released worldwide on March 27, 2018, for PlayStation 4. Aaron Judge is featured as the cover star
for the U.S. version, while Marcus Stroman is on the cover of the Canadian version. A limited amount of people were invited to a closed alpha, which began on
December 22, 2017, until December 26, 2017, to test the online servers. Those who pre-ordered the game received access to the game 4 days early, able to pick up
their copy of the game on March 23, 2018.
</item 74>

<item 75>
Instant replay in Major League Baseball
MLB was the last of the four major North American professional sports leagues to implement an instant replay review system. Instant replay review was first
implemented during the 2008 season. Under that system, only the umpire crew chief could initiate a review, and one or more members of the umpiring crew would
review the video at the stadium and render the decision to uphold or overturn the call. Only boundary home run calls could be reviewed, either if the initial
call was a home run but might not have been (e.g., spectator interference or a foul ball near the foul pole) or if the initial call was not a home run but might
have been (e.g., the ball hit an object such as a railing beyond the outfield wall and then bounced back onto the field).
</item 75>

<item 76>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 76>

<item 77>
List of Major League Baseball career on-base percentage leaders
In baseball statistics, on - base percentage (OBP) is a measure of how often a batter reaches base for any reason other than a fielding error, fielder's choice,
dropped or uncaught third strike, fielder's obstruction, or catcher's interference. OBP is calculated in Major League Baseball (MLB) by dividing the sum of
hits, walks, and times hit by a pitch by the sum of at - bats, walks, times hit by pitch and sacrifice flies. A hitter with a. 400 on - base percentage is
considered to be great and rare; only 55 players in MLB history with at least 3,000 career plate appearances (PA) have maintained such an OBP. Left fielder Ted
Williams, who played 19 seasons for the Boston Red Sox, has the highest career on - base percentage,. 4817, in MLB history. Williams led the American League
(AL) in on - base percentage in twelve seasons, the most such seasons for any player in the major leagues. Barry Bonds led the National League (NL) in ten
seasons, a NL record.
</item 77>

<item 78>
Mike Trout
Mike Trout Trout in 2018 Los Angeles Angels -- No. 27 Center fielder Born: (1991 - 08 - 07) August 7, 1991 (age 27) Vineland, New Jersey Bats: Right Throws:
Right MLB debut July 8, 2011, for the Los Angeles Angels of Anaheim MLB statistics (through September 22, 2018) Batting average. 307 Hits 1,187 Home runs 240
Runs batted in 648 Stolen bases 189 Teams Los Angeles Angels of Anaheim / Los Angeles Angels (2011 -- present) Career highlights and awards 7 × All - Star (2012
-- 2018) 2 × AL MVP (2014, 2016) AL Rookie of the Year (2012) 5 × Silver Slugger Award (2012 -- 2016) AL Hank Aaron Award (2014) AL RBI leader (2014) AL stolen
base leader (2012) 30 -- 30 club (2012) Hit for the cycle on May 21, 2013
</item 78>

<item 79>
Great American Ball Park
Statistic Player (s) / Team First game vs. Pittsburgh Pirates First hit Ken Griffey Jr. (a double) First home run Reggie Sanders, Pirates First Reds home run
Austin Kearns, later in the same game First ceremonial first pitch George H.W. Bush First at - bat Kenny Lofton (a ground out)
</item 79>

<item 80>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (626), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 80>

<item 81>
The Bronx
The Bronx is the home of the New York Yankees of Major League Baseball. The original Yankee Stadium opened in 1923 on 161st Street and River Avenue, a year that
saw the Yankees bring home their first of 27 World Series Championships. With the famous facade, the short right field porch and Monument Park, Yankee Stadium
has been home to many of baseball's greatest players including Babe Ruth, Lou Gehrig, Joe DiMaggio, Whitey Ford, Yogi Berra, Mickey Mantle, Reggie Jackson,
Derek Jeter and Mariano Rivera.
</item 81>

<item 82>
List of Major League Baseball single-game grand slam leaders
Every team which had a player hit two grand slams won their milestone games. These games have resulted in other single - game MLB records being set due to the
extreme offensive performance. Lazzeri, for example, proceeded to hit a third home run in the game and finished with a total of eleven runs batted in, an
American League record. Fernando Tatís became the only player to hit two grand slams in the same inning, when he attained the milestone, slugging two in the
third inning for the St. Louis Cardinals on April 23, 1999. In achieving the feat, he also set a new major league record with eight runs batted in a single
inning.
</item 82>

<item 83>
2018 Major League Baseball season
The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World
Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
</item 83>

<item 84>
Baseball uniform
In 1916, the Cleveland Indians became the first team to add numbers on their uniforms, positioned on the left sleeve of the home uniforms only. (Okkonen, p. 36,
p. 120) In 1929, numbers were first added on the backs of uniforms by the New York Yankees and the Cleveland Indians. By 1932, all major league baseball teams
had numbers on their players' uniforms. The Brooklyn Dodgers, in 1952, became the first baseball team to add numbers to the fronts of their uniforms. In 1960,
the Chicago White Sox were the first team to place players' names on the back of their jerseys, doing so on their road jerseys; within a few years, this
practice became almost universal in MLB, though to this day the Yankees only wear names on their uniforms for Players Weekend, a yearly event where alternate
uniforms with nicknames are used.
</item 84>

<item 85>
Major League Baseball All-Star Game Most Valuable Player Award
and Ken Griffey Jr.), and another were brothers (Roberto Alomar and Sandy Alomar, Jr.). Mike Trout of the Los Angeles Angels of Anaheim became the first player
ever to win the MVP award in back - to - back years in the 86 - year history of the MLB All - Star Game when he accomplished the feat in both 2014 and 2015.
Alex Bregman of the Houston Astros is the most recent MLB All - Star Game MVP, winning the award in 2018. Only six players have won the MVP award in the only
All - Star Game in which they appeared; LaMarr Hoyt, Bo Jackson, J.D. Drew, Melky Cabrera, Eric Hosmer, and Alex Bregman.
</item 85>

<item 86>
Roberto Clemente
317 Hits 3,000 Home runs 240 Runs batted in 1,305 Teams Pittsburgh Pirates (1955 -- 1972) Career highlights and awards 15 × All - Star (1960 -- 1967, 1969 --
1972) 2 × World Series champion (1960, 1971) NL MVP (1966) World Series MVP (1971) 12 × Gold Glove Award (1961 -- 1972) 4 × NL batting champion (1961, 1964,
1965, 1967) Pittsburgh Pirates # 21 retired Member of the National Baseball Hall of Fame Inducted 1973 Vote 92.7% (first ballot)
</item 86>

<item 87>
MLB Tonight
MLB Tonight is the signature program that airs on MLB Network and is simulcast on MLB Network Radio. The show offers complete coverage of all Major League
Baseball games from 6pm ET till 1am ET during the regular season, and gives news from all 30 MLB teams during the offseason. It is taped live in Studio 3 of the
MLB Network facility in Secaucus, New Jersey, but also features segments taped in Studio 42. The program aired from the beginning of Spring Training to the end
of the World Series and was replaced in the offseason by "Hot Stove", until it started to air in the offseason, and "Hot Stove" became MLB Network's weekday
morning show. The show won the Sports Emmy Award for best Daily Outstanding Studio Show for 2010, 2011, 2012, 2014 and 2015.
</item 87>

<item 88>
Boston Red Sox
The Boston Red Sox are an American professional baseball team based in Boston, Massachusetts. The Red Sox compete in Major League Baseball (MLB) as a member
club of the American League (AL) East division. The Red Sox have won nine World Series championships, tied for the third-most of any MLB team, and they have
played in 13. Their most recent appearance and win was in . In addition, they won the American League pennant, but were not able to defend their 1903 World
Series championship when the New York Giants refused to participate in the 1904 World Series. Founded in as one of the American League's eight charter
franchises, the Red Sox' home ballpark has been Fenway Park since . The "Red Sox" name was chosen by the team owner, John I. Taylor, "circa" 1908, following the
lead of previous teams that had been known as the "Boston Red Stockings", including the forerunner of the Atlanta Braves.
</item 88>

<item 89>
2,000-yard club
MVP OPOY HOF Retired Ref 1973 O.J. Simpson Buffalo Bills 14 332 2,003 12 6.0 143.1 7 Yes Yes 1985 Yes 1984 Eric Dickerson Los Angeles Rams 16 379 2,105 14 5.6
131.6 14 No No 1999 Yes 1997 Barry Sanders Detroit Lions 16 335 2,053 11 6.1 128.3 Yes Yes Yes 1998 Terrell Davis Denver Broncos 16 392 2,008 21 5.1 125.5 Yes
Yes 2017 Yes 5 2003 Jamal Lewis Baltimore Ravens 16 387 2,066 14 5.3 129.1 8 No Yes No Yes 6 2009 Chris Johnson Tennessee Titans 16 358 2,006 14 5.6 125.4 No
Yes N / E No 7 2012 Adrian Peterson Minnesota Vikings 16 348 2,097 12 6.0 131.1 Yes Yes N / E No
</item 89>

<item 90>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 90>

<item 91>
2017 Major League Baseball All-Star Game
The 2017 Major League Baseball All - Star Game was the 88th edition of the Major League Baseball All Star Game. The game was hosted by the Miami Marlins and was
played at Marlins Park on July 11, 2017. It was televised nationally by Fox. The game was the first since 2002 whose outcome did not determine home - field
advantage for the World Series; instead, the team with the better regular - season record will have home - field advantage. The Marlins were announced as the
hosts on February 10, 2015, by Major League Baseball Commissioner Rob Manfred; the game was the Marlins' first time hosting, leaving the Tampa Bay Rays as the
only MLB franchise not to have hosted an All - Star game.
</item 91>

<item 92>
Atlanta Braves
From 1991 to 2005, the Braves were one of the most successful teams in baseball, winning division titles an unprecedented 14 consecutive times (omitting the
strike - shortened 1994 season in which there were no official division champions), and producing the greatest pitching rotation in the history of baseball. The
Braves won the NL West 1991 -- 93 and the NL East 1995 -- 2005, and they returned to the playoffs as the National League Wild Card in 2010. The Braves advanced
to the World Series five times in the 1990s, winning the title in 1995. Since their debut in the National League in 1876, the franchise has won 17 divisional
titles, 17 National League pennants, and three World Series championships -- in 1914 as the Boston Braves, in 1957 as the Milwaukee Braves, and in 1995 in
Atlanta. The Braves are the only Major League Baseball franchise to have won the World Series in three different home cities.
</item 92>

<item 93>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 93>

<item 94>
List of Major League Baseball all-time leaders in home runs by pitchers
Wes Ferrell holds the all - time Major League Baseball record for home runs hit while playing the position of pitcher. He hit 37 as a pitcher. Baseball Hall of
Famers Bob Lemon and Warren Spahn are tied for second with 35 career home runs apiece. Red Ruffing, Earl Wilson, and Don Drysdale are the only other pitchers to
hit at least 25 home runs. Jack Stivetts hit a total of 35 home runs in his playing career, 21 as a pitcher.
</item 94>

<item 95>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (613), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 95>

<item 96>
Kobe Bryant
Bryant was voted the league MVP in 2008 and led his team to the 2008 NBA Finals as the first seed in the Western Conference. In the 2008 Summer Olympics, he won
a gold medal as a member of the U.S. men's basketball team, occasionally referred to as ``The Redeem Team ''. He won another gold medal at the 2012 Summer
Olympics. He led the Lakers to two more championships in 2009 and 2010, winning the Finals MVP award on both occasions.
</item 96>

<item 97>
Exhibition game
It also used to be commonplace to have a team play an exhibition against Minor League affiliates during the regular season, but worries of injuries to players,
along with travel issues, have made this very rare. Exhibitions between inter-city teams in different leagues, like Chicago's Crosstown Classic and New York's
Subway Series which used to be played solely as exhibitions for bragging rights are now blended into interleague play. The annual MLB All-Star Game, played in
July between players from AL teams and players from NL teams, was long considered an exhibition match, but as of 2003 this status was questioned because the
league whose team wins the All-Star game has been awarded home field advantage for the upcoming World Series.
</item 97>

<item 98>
Major League Baseball draft
While many NHL, NBA, and NFL draftees will eventually reach their respective leagues, the vast majority of players selected in the first - year player draft
will never play in a single MLB game, including many first - rounders. For example, only 31 of 52 first - round draft picks in the 1997 draft eventually made a
big - league appearance, and only 13 of those 31 appeared in more than 100 games as of 2009. In 1997's sixth round, only five of the 30 players selected
eventually made a big league appearance, and only two of those five (Tim Hudson and Matt Wise) played more than 40 innings in the majors. Further illustrating
the unpredictability of the draft's middle and later rounds, none of the 30 players selected in the 18th round ever reached the major leagues, but the 19th
round eventually produced an all - star and World Series MVP, David Eckstein.
</item 98>

<item 99>
Major League Baseball wild card
In Major League Baseball (MLB), the wild - card teams are the two teams in each of the two leagues (American and National) that have qualified for the
postseason despite failing to win their division. Both teams in each league possess the two best winning percentages in their respective league after the three
division winners. The wild card was first instituted in MLB in 1994, with one wild - card team per league advancing to the Division Series in the postseason to
face a division winner. In 2012, the system was modified to add a second wild - card team per league and pit each league's wild - card teams against each other
in a play - in game -- the MLB wild - card game -- the winner of which would then advance to the Division Series and play the team with the best record. This
system ensures that the team with the second - best record in each league, after the three division winners and the team with the first - best record in the
league that is a non-division winner, will also get a postseason berth, even if it is n't a division champion.
</item 99>

<item 100>
2003 World Series
The 2003 World Series was the championship series of Major League Baseball's (MLB) 2003 season. The 99th edition of the World Series, it was a best - of - seven
playoff between the National League (NL) champion Florida Marlins and the American League (AL) champion New York Yankees; the Marlins defeated the heavily
favored Yankees, four games to two. The series was played from October 18 -- 25, 2003. This is the most recent Series in which the losing team outscored the
winning team; the Yankees lost, despite outscoring the Marlins 21 -- 17 in the Series. This was the Marlins' second World Series championship win, having won
their first in 1997. As of 2017, this is the Marlins' last appearance not only in the World Series, but in the postseason at all.
</item 100>
=== END ITEM id=d0e127e798b6a7da ===
