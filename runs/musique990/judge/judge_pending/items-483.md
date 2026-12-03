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

=== ITEM id=de91c2e3d2f312e5 ===
Gold sentences and facts:
Sentence 0: Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants). The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010. From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated to Georgia.
  Fact 0.0: Richmond is not home to any major league professional sports teams.
  Fact 0.1: Since 2013, the Washington Redskins of the National Football League have held their summer training camp in Richmond.
  Fact 0.2: Richmond has several minor league sports.
  Fact 0.3: The Richmond Kickers play in the USL Professional Division, which is the third tier of American soccer.
  Fact 0.4: The Richmond Flying Squirrels play in the Class AA Eastern League of Minor League Baseball.
  Fact 0.5: The Richmond Flying Squirrels are an affiliate of the San Francisco Giants.
  Fact 0.6: The Richmond Kickers began playing in Richmond in 1993.
  Fact 0.7: The Richmond Kickers currently play at City Stadium.
  Fact 0.8: The Richmond Flying Squirrels opened their first season at The Diamond on April 15, 2010.
  Fact 0.9: From 1966 through 2008, Richmond was home to the Richmond Braves.
  Fact 0.10: The Richmond Braves were a AAA affiliate of the Atlanta Braves of Major League Baseball.
  Fact 0.11: The Richmond Braves franchise relocated to Georgia, ending its time in Richmond.
Sentence 1: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 1.0: Fort Hill is also known as the John C. Calhoun Mansion and Library.
  Fact 1.1: Fort Hill is a National Historic Landmark.
  Fact 1.2: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 1.3: Fort Hill was the home of John C. Calhoun from 1825 to 1850.
  Fact 1.4: John C. Calhoun was a leading national politician of the period.
  Fact 1.5: Fort Hill is now a museum and library maintained in Calhoun's memory.
Sentence 2: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 2.0: Clemson University has 23,406 students.
  Fact 2.1: University of South Carolina has 34,618 students.
  Fact 2.2: Clemson University is located in Clemson.
  Fact 2.3: University of South Carolina is located in Columbia.
  Fact 2.4: Clemson University's school colors are Clemson Orange and Regalia.
  Fact 2.5: University of South Carolina's school colors are Garnet and Black.
  Fact 2.6: Clemson University's nickname is Tigers.
  Fact 2.7: University of South Carolina's nickname is Gamecocks.
  Fact 2.8: Clemson University's mascot is The Tiger and The Tiger Cub.
  Fact 2.9: University of South Carolina's mascot is Cocky.
  Fact 2.10: Clemson University has 5 national championships.
  Fact 2.11: University of South Carolina has 10 national championships.
Sentence 3: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 3.0: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries.
  Fact 3.1: In March's Super Tuesday, Kerry won the Minnesota caucuses.
  Fact 3.2: Dean had withdrawn from the race two weeks earlier.
  Fact 3.3: Dean won his home state of Vermont.
  Fact 3.4: Edwards finished only slightly behind Kerry in Georgia.
  Fact 3.5: Edwards failed to win a single state other than South Carolina.
  Fact 3.6: Edwards chose to withdraw from the presidential race.
  Fact 3.7: Sharpton followed suit a couple weeks later.
  Fact 3.8: Kuninch did not leave the race officially until July.

Retrieved items:
<item 1>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 1>

<item 2>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 2>

<item 3>
Atlanta Braves
From 1991 to 2005, the Braves were one of the most successful teams in baseball, winning division titles an unprecedented 14 consecutive times (omitting the
strike - shortened 1994 season in which there were no official division champions), and producing the greatest pitching rotation in the history of baseball. The
Braves won the NL West 1991 -- 93 and the NL East 1995 -- 2005, and they returned to the playoffs as the National League Wild Card in 2010. The Braves advanced
to the World Series five times in the 1990s, winning the title in 1995. Since their debut in the National League in 1876, the franchise has won 17 divisional
titles, 17 National League pennants, and three World Series championships -- in 1914 as the Boston Braves, in 1957 as the Milwaukee Braves, and in 1995 in
Atlanta. The Braves are the only Major League Baseball franchise to have won the World Series in three different home cities.
</item 3>

<item 4>
Boston Red Sox
The Boston Red Sox are an American professional baseball team based in Boston, Massachusetts. The Red Sox compete in Major League Baseball (MLB) as a member
club of the American League (AL) East division. The Red Sox have won nine World Series championships, tied for the third-most of any MLB team, and they have
played in 13. Their most recent appearance and win was in . In addition, they won the American League pennant, but were not able to defend their 1903 World
Series championship when the New York Giants refused to participate in the 1904 World Series. Founded in as one of the American League's eight charter
franchises, the Red Sox' home ballpark has been Fenway Park since . The "Red Sox" name was chosen by the team owner, John I. Taylor, "circa" 1908, following the
lead of previous teams that had been known as the "Boston Red Stockings", including the forerunner of the Atlanta Braves.
</item 4>

<item 5>
1999 Major League Baseball draft
Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring,
Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe
Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University
of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern
California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett
Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds
Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor
University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville,
</item 5>

<item 6>
Great American Ball Park
Statistic Player (s) / Team First game vs. Pittsburgh Pirates First hit Ken Griffey Jr. (a double) First home run Reggie Sanders, Pirates First Reds home run
Austin Kearns, later in the same game First ceremonial first pitch George H.W. Bush First at - bat Kenny Lofton (a ground out)
</item 6>

<item 7>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 7>

<item 8>
Roxbury High Fort
Roxbury High Fort is a historic fort site on Beech Glen Street at Fort Avenue in the Roxbury neighborhood of Boston, Massachusetts. The site now contains a
small park and the Cochituate Standpipe, also known as Fort Hill Tower, built in 1869. The fort site was added to the National Register of Historic Places in
1973. The site inspired the name of the Fort Hill neighborhood which surrounds the area of the High Fort.
</item 8>

<item 9>
Brantley York
Richard Brantley York (January 3, 1805 – October 7, 1891) was a Methodist minister and educator best known for founding and serving as president of the
institution that would become Duke University, Union Institute Academy in Randolph County, North Carolina. Overall, York founded six schools.
</item 9>

<item 10>
1999 Major League Baseball draft
Massachusetts) 18 Richard Stahl Baltimore Orioles Newton County HS (Covington, Georgia) 19 Alex Ríos Toronto Blue Jays OF San Pedro Martin HS (Guaynabo, PR) 20
Vince Faison San Diego Padres OF Toombs County HS (Lyons, Georgia) 21 Larry Bigbie Baltimore Orioles OF Ball State University 22 Matt Ginter Chicago White Sox
Mississippi State University 23 Keith Reed Baltimore Orioles OF Providence College 24 Kurt Ainsworth San Francisco Giants Louisiana State University 25 Mike
MacDougal Kansas City Royals Wake Forest University 26 Ben Christensen Chicago Cubs Wichita State University 27 David Walling New York Yankees University of
Arkansas 28 Gerik Baxter San Diego Padres Edmonds Woodway HS (Edmonds, Washington) 29 Omar Ortíz San Diego Padres University of Texas - Pan American 30 Chance
Caple St. Louis Cardinals Texas A&M University
</item 10>

<item 11>
Buffalo Braves
The Buffalo Braves were an American professional basketball franchise based in Buffalo, New York. The Braves competed in the National Basketball Association
(NBA) as a member club of the league's Eastern Conference Atlantic Division from 1970 until 1978. In 1978, Braves owner John Y. Brown Jr. swapped franchises
with then - Boston Celtics owner Irv Levin, who then moved the team to San Diego, where it was renamed the San Diego Clippers. The franchise moved to Los
Angeles in 1984, and is now known as the Los Angeles Clippers.
</item 11>

<item 12>
Richmond Arena
It served as the site of basketball games for the Spiders from 1954 through 1971, and was a "regional" home of the Virginia Squires of the American Basketball
Association during their first year in the Commonwealth. It also served as the site of the Southern Conference men's basketball championship tournament from
1955 through 1963. In addition to basketball, the 5,152-seat arena also played host to numerous exhibitions, concerts and professional wrestling and boxing
events. The largest crowd to ever see an event in the building was 6,022 for a Harlem Globetrotters game in 1955.
</item 12>

<item 13>
Raid on Richmond
Prior to the beginning of the raid, Thomas Jefferson, the then - Governor of Virginia, had moved the capital of Virginia from Williamsburg to Richmond, because
of its strategically central, defensible location. In the event of an attack, Jefferson moved all of the town's military supplies to a foundry five miles
outside of Richmond. Little did Jefferson know how big of an attack would soon follow.
</item 13>

<item 14>
Penn State Nittany Lions football
Established in 1887, the Nittany Lions have achieved numerous on - field successes, the most notable of which include two consensus national championships (1982
and 1986), four Big Ten Conference Championships (in 1994, 2005, 2008, and 2016), and 48 appearances in college bowl games, with a postseason bowl record of 29
-- 17 -- 2. The team is also # 8 all - time in total - wins, one game behind Oklahoma and Alabama. The Nittany Lions play their home games at Beaver Stadium,
located on - campus in University Park, Pennsylvania. With an official seating capacity of 106,572, Beaver Stadium is the second - largest stadium in the
western hemisphere, behind only Michigan Stadium in Ann Arbor, Michigan. The team is currently coached by James Franklin.
</item 14>

<item 15>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 15>

<item 16>
Veterans Memorial Soccer Complex
Hoops Family Field at Veterans Memorial Soccer Complex is a 1,006-capacity soccer-specific stadium in Huntington, West Virginia where it is the home of Marshall
University's men and women soccer teams. It was built on the former site of the Veterans Memorial Fieldhouse, which was demolished in order to build the
stadium. An inaugural double-header took place on August 23, 2013. The men's team held a scrimmage against Marshall alumni from past years resulting in a 2–0
victory. The women's team faced the Campbell University Fighting Camels and won 3–0.
</item 16>

<item 17>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 17>

<item 18>
Iron Bowl
For much of the 20th century, the game was played every year in Birmingham at Legion Field, with Alabama winning 34 games and Auburn 19. Four games were played
in Montgomery, Alabama, with each team winning two. Since 2000, the games have been played at Jordan -- Hare Stadium in Auburn every odd - numbered year and at
Bryant -- Denny Stadium in Tuscaloosa every even - numbered year. Auburn has a 9 -- 5 record in games played at Jordan -- Hare Stadium and a 7 -- 4 record in
games played in Tuscaloosa, with 5 of those wins coming at Bryant - Denny.
</item 18>

<item 19>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 19>

<item 20>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 20>

<item 21>
Battle of Rich Mountain
The Battle of Rich Mountain took place on July 11, 1861, in Randolph County, Virginia (now West Virginia) as part of the Operations in Western Virginia Campaign
during the American Civil War.
</item 21>

<item 22>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 22>

<item 23>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 23>

<item 24>
2016 NCAA Division I Baseball Tournament
With each team winning a game in the championship series to force a winner - take - all Game 3, the tournament reached the maximum of 17 games for the first
time since 2003 when the finals expanded to best - of - three format (as opposed to a single, winner - take - all championship game). Coastal Carolina won the
deciding game, 4 - 3, becoming the first team since 1956 to win the title in its first CWS appearance. Coastal Carolina won six elimination games in NCAA
post-season play -- one in a Regional, three in the CWS double - elimination bracket, and two in the Championship Series. The runner - up, Arizona, won six
elimination games -- three in a Regional and three in the CWS double - elimination bracket, but lost their 7th, the last game of the Championship Series.
</item 24>

<item 25>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 25>

<item 26>
2004 United States presidential election
In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island
primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only
slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed
suit a couple weeks later. Kuninch did not leave the race officially until July.
</item 26>

<item 27>
History of the Philadelphia Eagles
The 1940s would prove a tumultuous and ultimately triumphant decade for the young club. In 1940, the team moved from Philadelphia Municipal Stadium to Shibe
Park. Lud Wray's half - interest in the team was purchased by Art Rooney, who had just sold the Pittsburgh Steelers to Alexis Thompson. Soon thereafter, Bell /
Rooney and Thompson swapped franchises, but not teams. Bell / Rooney's entire Eagles' corporate organization, including most of the players, moved to Pittsburgh
(The Steelers' corporate name remained ``Philadelphia Football Club, Inc. ''until 1945) and Thompson's Steelers moved to Philadelphia, leaving only the team
nicknames in their original cities. Since NFL franchises are territorial rights distinct from individual corporate entities, the NFL does not consider this a
franchise move and considers the current Philadelphia Eagles as a single unbroken entity from 1933. (1)
</item 27>

<item 28>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 28>

<item 29>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 29>

<item 30>
Charlotte 49ers
The Charlotte 49ers represent the NCAA Division I sports teams of the University of North Carolina at Charlotte. A founding member of Conference USA (C-USA),
Charlotte rejoined the conference in 2013 after spending eight years as a member of the Atlantic 10 Conference. Previously, Charlotte was a charter member of
the Sun Belt Conference and was a member of the Metro Conference.
</item 30>

<item 31>
Arkansas Razorbacks football
The Arkansas Razorbacks football program represents the University of Arkansas, located in Fayetteville, Arkansas, in the sport of American football. The
Razorbacks compete in the Football Bowl Subdivision (FBS) of the National Collegiate Athletic Association (NCAA) and the Western Division of the Southeastern
Conference (SEC). The program has 1 claimed national championship awarded by the Football Writers Association of America (FWAA) and Helms Athletic Foundation
(HAF) in 1964, 1 unclaimed national championship awarded by the Foundation for the Analysis of Competitions and Tournaments (FACT) in 1977, 13 conference
championships, 45 All - Americans, and an all - time record of 701 -- 475 -- 40. The Razorbacks are the 23rd - ranked team in college football history by total
number of wins. Home games are played at locations on or near the two largest campuses of the University of Arkansas System: Donald W. Reynolds Razorback
Stadium in Fayetteville, and War Memorial Stadium in Little Rock.
</item 31>

<item 32>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
</item 32>

<item 33>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 33>

<item 34>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 34>

<item 35>
Richmond, Virginia
Richmond's original street grid, laid out in 1737, included the area between what are now Broad, 17th, and 25th Streets and the James River. Modern Downtown
Richmond is located slightly farther west, on the slopes of Shockoe Hill. Nearby neighborhoods include Shockoe Bottom, the historically significant and
low-lying area between Shockoe Hill and Church Hill, and Monroe Ward, which contains the Jefferson Hotel. Richmond's East End includes neighborhoods like
rapidly gentrifying Church Hill, home to St. John's Church, as well as poorer areas like Fulton, Union Hill, and Fairmont, and public housing projects like
Mosby Court, Whitcomb Court, Fairfield Court, and Creighton Court closer to Interstate 64.
</item 35>

<item 36>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 36>

<item 37>
Boston Red Sox
The Boston Red Sox are an American professional baseball team based in Boston, Massachusetts. The Red Sox compete in Major League Baseball (MLB) as a member
club of the American League (AL) East division. The Red Sox have won eight World Series championships and have played in twelve. Founded in 1901 as one of the
American League's eight charter franchises, the Red Sox 'home ballpark has been Fenway Park since 1912. The ``Red Sox ''name was chosen by the team owner, John
I. Taylor, around 1908, following the lead of previous teams that had been known as the`` Boston Red Stockings'', including the forerunner of the Atlanta
Braves.
</item 37>

<item 38>
Mary Birdsall
Her Richmond home is a model of progressive architecture as espoused by Catherine Beecher, and is listed on the National Register of Historic Places. Birdsall
died in Philadelphia in 1894 and was interred at Earlham Cemetery in Richmond.
</item 38>

<item 39>
Richmond, Virginia
The Richmond area also has two railroad stations served by Amtrak. Each station receives regular service from north of Richmond including Washington, D.C.,
Philadelphia, and New York. The suburban Staples Mill Road Station is located on a major north-south freight line and receives all service to and from all
points south including, Raleigh, Durham, Savannah, Newport News, Williamsburg and Florida. Richmond's only railway station located within the city limits, the
historic Main Street Station, was renovated in 2004. As of 2010, the station only receives trains headed to and from Newport News and Williamsburg due to track
layout. As a result, the Staples Mill Road station receives more trains and serves more passengers overall.
</item 39>

<item 40>
Richmond, Virginia
The Richmond Times-Dispatch, the local daily newspaper in Richmond with a Sunday circulation of 120,000, is owned by BH Media, a subsidiary of Warren Buffett's
Berkshire Hathaway company. Style Weekly is a standard weekly publication covering popular culture, arts, and entertainment, owned by Landmark Communications.
RVA Magazine is the city's only independent art music and culture publication, was once monthly, but is now issued quarterly. The Richmond Free Press and the
Voice cover the news from an African-American perspective.
</item 40>

<item 41>
Franklinton Elementary School (North Carolina)
Franklinton Elementary School is a public school for primary education located in Franklinton, North Carolina, United States. The multi-building complex was
originally known as B.F. Person-Albion High School, which had educated African-American students, before schools were fully integrated in 1969. This school
currently serves pre-kindergarten through 5th grade for students residing in the Franklinton area.
</item 41>

<item 42>
Boston
The area's many colleges and universities are active in college athletics. Four NCAA Division I members play in the city—Boston College, Boston University,
Harvard University, and Northeastern University. Of the four, only Boston College participates in college football at the highest level, the Football Bowl
Subdivision. Harvard participates in the second-highest level, the Football Championship Subdivision.
</item 42>

<item 43>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 43>

<item 44>
Glade Hill, Virginia
Glade Hill (also known as Gladehill) is an unincorporated community in Franklin County, Virginia, United States. Glade Hill is located on Virginia State Route
40 east of Rocky Mount. Glade Hill has a post office with ZIP code 24092, which opened on April 1, 1837.
</item 44>

<item 45>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 45>

<item 46>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 46>

<item 47>
Sheridan Snyder Tennis Center
The Sheridan Snyder Tennis Center at the University of Virginia opened in 1997 right next to Memorial Gymnasium. The 13-court facility showcases Virginia's
men's and women's tennis teams.
</item 47>

<item 48>
Clemson–South Carolina rivalry
College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia
Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
</item 48>

<item 49>
Ted Wright Stadium
Ted Wright Stadium is a 13,500-seat multi-purpose stadium in Savannah, Georgia. The facility is located on the campus of Savannah State University and is named
in honor of Theodore Wright who served as the Tiger's head football coach from 1947-1949.
</item 49>

<item 50>
Richmond, Virginia
Richmond city government consists of a city council with representatives from nine districts serving in a legislative and oversight capacity, as well as a
popularly elected, at-large mayor serving as head of the executive branch. Citizens in each of the nine districts elect one council representative each to serve
a four-year term. Beginning with the November 2008 election Council terms was lengthened to 4 years. The city council elects from among its members one member
to serve as Council President and one to serve as Council Vice President. The city council meets at City Hall, located at 900 E. Broad St., 2nd Floor, on the
second and fourth Mondays of every month, except August.
</item 50>
=== END ITEM id=de91c2e3d2f312e5 ===
