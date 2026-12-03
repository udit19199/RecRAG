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

=== ITEM id=1a377016a005fe04 ===
Gold sentences and facts:
Sentence 0: At Madison Square Garden, New Yorkers can watch the New York Knicks play NBA basketball, while the New York Liberty play in the WNBA. The Barclays Center in Brooklyn is home to the Brooklyn Nets NBA basketball team. The Nets began playing in Brooklyn in 2012, the first major professional sports team to play in the historic borough in half a century. Before the merger of the defunct American Basketball Association with the NBA during the 1976 -- 1977 season, the New York Nets, who shared the same home stadium (Nassau Veterans Memorial Coliseum) on Long Island with the NHL's New York Islanders, were a two - time champion in the ABA and starred the famous Hall of Fame forward Julius Erving. During the first season of the merger (1976 -- 77), the Nets continued to play on Long Island, although Erving's contract had by then been sold to the Philadelphia 76ers. The Nets transferred to New Jersey then next season and became known as the New Jersey Nets, and later moved to Brooklyn prior to the 2012 -- 2013 NBA season.
  Fact 0.0: At Madison Square Garden, New Yorkers can watch the New York Knicks play NBA basketball.
  Fact 0.1: At Madison Square Garden, New Yorkers can watch the New York Liberty play in the WNBA.
  Fact 0.2: The Barclays Center in Brooklyn is home to the Brooklyn Nets NBA basketball team.
  Fact 0.3: The Nets began playing in Brooklyn in 2012.
  Fact 0.4: The Nets were the first major professional sports team to play in the historic borough of Brooklyn in half a century.
  Fact 0.5: The American Basketball Association was defunct before its merger with the NBA during the 1976-1977 season.
  Fact 0.6: Before the merger, the New York Nets shared the home stadium Nassau Veterans Memorial Coliseum on Long Island with the NHL's New York Islanders.
  Fact 0.7: The New York Nets were a two-time champion in the ABA.
  Fact 0.8: The New York Nets starred the Hall of Fame forward Julius Erving.
  Fact 0.9: During the first season of the merger (1976-77), the Nets continued to play on Long Island.
  Fact 0.10: During the first season of the merger, Erving's contract had by then been sold to the Philadelphia 76ers.
  Fact 0.11: The Nets transferred to New Jersey the next season.
  Fact 0.12: The Nets became known as the New Jersey Nets.
  Fact 0.13: The New Jersey Nets later moved to Brooklyn prior to the 2012-2013 NBA season.
Sentence 1: Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
  Fact 1.0: Jim Foster was a promotions manager with the National Football League.
  Fact 1.1: Jim Foster conceived of indoor football while watching an indoor soccer match at Madison Square Garden in 1981.
  Fact 1.2: While at the game, Jim Foster wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay.
  Fact 1.3: Jim Foster presented the idea to a few friends at the NFL offices, where he received praise and encouragement for his concept.
  Fact 1.4: After solidifying the rules and a business plan, and supplemented with sketches by a professional artist, Jim Foster presented his idea to various television networks.
  Fact 1.5: Jim Foster reached an agreement with NBC for a "test game."

Retrieved items:
<item 1>
Washington Capitals
The Washington Capitals are a professional ice hockey team based in Washington, D.C. They are members of the Metropolitan Division of the Eastern Conference of
the National Hockey League (NHL). The Capitals are owned by Monumental Sports & Entertainment, headed by Ted Leonsis. From 1974 to 1997 the Capitals played
their home games at the Capital Centre, in Landover, Maryland (a suburb of Washington, D.C.). In 1997 the team moved to the arena now called Capital One Arena,
their present home arena in Washington, D.C.
</item 1>

<item 2>
California Golden Seals
The California Golden Seals were a team in the National Hockey League (NHL) from 1967 to 1976. Initially named California Seals, the team was renamed Oakland
Seals partway through the 1967 -- 68 season (on December 8, 1967), and then to California Golden Seals in 1970. The Seals were one of six teams added to the
league as part of the 1967 NHL expansion. Based in Oakland, California, they played their home games at the Oakland -- Alameda County Coliseum Arena. However,
the Seals were never successful at the gate, and eventually moved to Cleveland to become the Cleveland Barons in 1976.
</item 2>

<item 3>
History of the Philadelphia Eagles
The 1940s would prove a tumultuous and ultimately triumphant decade for the young club. In 1940, the team moved from Philadelphia Municipal Stadium to Shibe
Park. Lud Wray's half - interest in the team was purchased by Art Rooney, who had just sold the Pittsburgh Steelers to Alexis Thompson. Soon thereafter, Bell /
Rooney and Thompson swapped franchises, but not teams. Bell / Rooney's entire Eagles' corporate organization, including most of the players, moved to Pittsburgh
(The Steelers' corporate name remained ``Philadelphia Football Club, Inc. ''until 1945) and Thompson's Steelers moved to Philadelphia, leaving only the team
nicknames in their original cities. Since NFL franchises are territorial rights distinct from individual corporate entities, the NFL does not consider this a
franchise move and considers the current Philadelphia Eagles as a single unbroken entity from 1933. (1)
</item 3>

<item 4>
New York City
New York City is home to the headquarters of the National Football League, Major League Baseball, the National Basketball Association, the National Hockey
League, and Major League Soccer. The New York metropolitan area hosts the most sports teams in these five professional leagues. Participation in professional
sports in the city predates all professional leagues, and the city has been continuously hosting professional sports since the birth of the Brooklyn Dodgers in
1882. The city has played host to over forty major professional teams in the five sports and their respective competing leagues, both current and historic. Four
of the ten most expensive stadiums ever built worldwide (MetLife Stadium, the new Yankee Stadium, Madison Square Garden, and Citi Field) are located in the New
York metropolitan area. Madison Square Garden, its predecessor, as well as the original Yankee Stadium and Ebbets Field, are some of the most famous sporting
venues in the world, the latter two having been commemorated on U.S. postage stamps.
</item 4>

<item 5>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 5>

<item 6>
Arena Football League
Plans for arena football were put on hold in 1982 as the United States Football League was launched. Foster left the NFL to accept a position in the USFL. He
eventually became executive vice-president with the Chicago Blitz, where he returned to his concept of arena football. In 1983, he began organizing the test
game in his spare time from his job with the Blitz. By 1985, the USFL had ceased football operations and he began devoting all his time to arena football, and
on April 27, 1986, his concept was realized when the test game was played.
</item 6>

<item 7>
Super Bowl curse
The home field curse affects the host team of the Super Bowl. So far no team has yet managed to reach the Super Bowl in their home stadium. Four teams with
Super Bowls in their home venue have qualified for the divisional playoffs: the 1994 Miami Dolphins, the 1998 Miami Dolphins, the 2016 Houston Texans, and the
2017 Minnesota Vikings, the Vikings being the first to qualify for their conference's title game. From 1966 -- 2011 (excluding the six Super Bowl games held in
a stadium without a professional team), the Super Bowl host team has had 11 winning seasons, four split seasons, and 25 losing seasons. Mathematically, the
probability of that many losing seasons or more occurring by chance (assuming a 50 percent chance of having a losing season (disregarding. 500 seasons)) is 7.69
percent. It should be noted, however, that the Super Bowl host stadium is selected several years before the game is played, without regard to the teams that
qualify.
</item 7>

<item 8>
Milwaukee Badgers
The Milwaukee Badgers were a professional American football team, based in Milwaukee, Wisconsin, that played in the National Football League from 1922 to 1926.
The team played its home games at Athletic Park, later known as Borchert Field, on Milwaukee's north side. The team was notable for having a large number of
African-American players for the time.
</item 8>

<item 9>
Touchback
In standard outdoor American football, the team awarded the touchback receives possession of the ball at its own 25 - yard line in college football, and the 25
yard - line for professional football, on kickoffs and free kicks after a safety as of the 2012 season. In arena football, and other indoor football games, a
touchback results in the team awarded the touchback receiving the football at its own 3 - yard line. This can result from any of the above events except for
punting, which is not a part of arena football. (In arena football, a kicked ball usually bounces back into play off of the rebound nets, but the above can
still occur when the ball lands in the slack nets behind the goalposts after a kickoff, passes under the rebound nets and out of play, or in the event of
fumbles and interceptions.)
</item 9>

<item 10>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 10>

<item 11>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 11>

<item 12>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 12>

<item 13>
Finley Stadium
W. Max Finley Stadium (commonly called Finley Stadium) is the home stadium for the University of Tennessee at Chattanooga football team, UTC soccer, and
Chattanooga FC (NPSL), an amateur Division 4 soccer team. The stadium also hosts various high school sports and musical concerts. It is located in Chattanooga,
Tennessee, United States. The stadium, which opened in 1997, has a current capacity of 20,668, and hosted the NCAA Division I National Championship Game from
its opening season through 2009, after which the game moved to Pizza Hut Park in the Dallas suburb of Frisco, Texas.
</item 13>

<item 14>
Kimbrough Memorial Stadium
Kimbrough Memorial Stadium is a stadium in Canyon, Texas. It is owned by Canyon Independent School District, and is primarily primarily used for American
football. It is the home stadium for Canyon High School and Randall High School of Canyon Independent School District, and is the former home of West Texas A&M
University. The stadium holds 20,000 people and was built in 1959. It was originally called Buffalo Bowl on Canyon Hill but was renamed Kimbrough Memorial
Stadium in 1971 in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
</item 14>

<item 15>
NFL regular season
From 1961 through 1977, the NFL schedule consisted of fourteen regular season games played over fourteen weeks, except in 1966. Opening weekend typically was
the weekend after Labor Day, or rarely two weekends after Labor Day. Teams played six or seven exhibition games. In 1966 (and 1960), the NFL had an odd number
of franchises, so one team was idle each week. In 1978, the league changed the schedule to include sixteen regular season games and four exhibition games. From
1978 through 1989, the sixteen games were played over sixteen weeks.
</item 15>

<item 16>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 16>

<item 17>
Event Center Arena
Annually, the Event Center hosts the FIRST Robotics Competition Silicon Valley Regional. The San Jose State University Career Center also uses the arena to host
its fall and spring career fairs, which generally feature hundreds of potential employers for students of San José State University.
</item 17>

<item 18>
Sports in the New York metropolitan area
At Madison Square Garden, New Yorkers can watch the New York Knicks play NBA basketball, while the New York Liberty play in the WNBA. The Barclays Center in
Brooklyn is home to the Brooklyn Nets NBA basketball team. The Nets began playing in Brooklyn in 2012, the first major professional sports team to play in the
historic borough in half a century. Before the merger of the defunct American Basketball Association with the NBA during the 1976 -- 1977 season, the New York
Nets, who shared the same home stadium (Nassau Veterans Memorial Coliseum) on Long Island with the NHL's New York Islanders, were a two - time champion in the
ABA and starred the famous Hall of Fame forward Julius Erving. During the first season of the merger (1976 -- 77), the Nets continued to play on Long Island,
although Erving's contract had by then been sold to the Philadelphia 76ers. The Nets transferred to New Jersey then next season and became known as the New
Jersey Nets, and later moved to Brooklyn prior to the 2012 -- 2013 NBA season.
</item 18>

<item 19>
California Golden Seals
The California Golden Seals were a professional ice hockey club that competed in the National Hockey League (NHL) from 1967 to 1976. Initially named the
California Seals, the team was renamed the Oakland Seals partway through the 1967–68 season (on December 8, 1967) and then to the California Golden Seals in
1970, after two games as the Bay Area Seals. The Seals were one of six teams added to the league as part of the 1967 NHL expansion. Based in Oakland,
California, they played their home games at the Oakland–Alameda County Coliseum Arena. The Seals were never successful at the gate, qualifying for the
postseason in only two of their nine seasons and failing to obtain a winning record in each, and eventually moved to Cleveland to become the Cleveland Barons in
1976. They are the only franchise from the 1967 expansion to not reach the Stanley Cup Finals.
</item 19>

<item 20>
Lehigh Valley IronPigs
The Lehigh Valley IronPigs are a professional Minor League Baseball team that plays in the International League. The IronPigs are the Triple-A affiliate of the
Philadelphia Phillies. The team plays their home games at Coca-Cola Park in Allentown, Pennsylvania. Coca-Cola Park, which opened for the start of the IronPigs'
first season in 2008, seats up to 8,100, with a capacity of 10,000, and cost $50.25 million to complete. In 2016, "Forbes" listed the IronPigs as the
fourth-most valuable Minor League Baseball team with a value of $43 million.
</item 20>

<item 21>
BC Lions
The BC Lions are a professional Canadian football team competing in the West Division of the Canadian Football League (CFL). Based in Vancouver, British
Columbia, the Lions play their home games at BC Place.
</item 21>

<item 22>
Super Bowl
The NFL owners meet to make a selection on the site, usually three to five years prior to the event. In 2007, NFL commissioner Roger Goodell suggested that a
Super Bowl might be played in London, perhaps at Wembley Stadium. The game has never been played in a region that lacks an NFL franchise; seven Super Bowls have
been played in Los Angeles, but none were held there in the 21 - year period when the league had no team in the area. New Orleans, the site of the 2013 Super
Bowl, invested more than $1 billion in infrastructure improvements in the years leading up to the game.
</item 22>

<item 23>
Steve Bell (soccer)
Steve Bell (born January 7, 1975) is a retired American soccer midfielder who played professionally in the Continental Indoor Soccer League and USL A-League. He
is a play-by-play soccer broadcaster and sideline reporter for the Fox Soccer Channel.
</item 23>

<item 24>
Pittsburgh Condors
The Pittsburgh Condors were a professional basketball team in the original American Basketball Association. Originally called the Pittsburgh Pipers, they were a
charter franchise of the ABA and captured the first league title. The team played their home games in Pittsburgh's Civic Arena.
</item 24>

<item 25>
Hamburg Sea Devils
The Hamburg Sea Devils were an American football team that played in NFL Europa from 2005 to 2007. They played their home games at Hamburg's Volksparkstadion
(also home to the German football team Hamburger SV). They played their first game on 2 April 2005 losing 24–23 to the Cologne Centurions (who were the newest
NFL Europe franchise before the Sea Devils). The Sea Devils' first win came in Week 3 of the 2005 season, with a 31–24 home victory over the then-struggling
Rhein Fire.
</item 25>

<item 26>
Philadelphia Eagles
The Philadelphia Eagles are a professional American football franchise based in Philadelphia, Pennsylvania. The Eagles compete in the National Football League
(NFL) as a member club of the league's National Football Conference (NFC) East division. They are Super Bowl champions, having won Super Bowl LII in 2018: their
first Super Bowl in franchise history, and their fourth NFL title overall, after winning the Championship Game in 1948, 1949, and 1960.
</item 26>

<item 27>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 27>

<item 28>
Original Six
Part of a series on the History of the NHL National Hockey League Founding (1917 -- 1942) Original Six (1942 -- 1967) Expansion era (1967 -- 1992) Modern era
(1992 -- present) Ice hockey portal
</item 28>

<item 29>
2017 Arena Football League season
The 2017 Arena Football League season is the 30th season in the history of the Arena Football League (AFL). Prior to the start of the season, the league
contracted to five teams. The 14 - game regular season began on April 7, 2017, when the two new teams, the Baltimore Brigade and the Washington Valor, faced off
in the Verizon Center, and ended on August 5, 2017, when the Tampa Bay Storm lost against the Philadelphia Soul.
</item 29>

<item 30>
Chicago Cubs
The Chicago White Stockings, (today's Chicago Cubs), began spring training in Hot Springs, Arkansas in 1886. President Albert Spalding (founder of Spalding
Sporting Goods) and player/manager Cap Anson brought their players to Hot Springs and played at the Hot Springs Baseball Grounds. The concept was for the
players to have training and fitness before the start of the regular season. After the White Stockings had a successful season in 1886, winning the National
League Pennant, other teams began bringing their players to "spring training".  The Chicago Cubs, St. Louis Browns, New York Yankees, St. Louis Cardinals,
Cleveland Spiders, Detroit Tigers, Pittsburgh Pirates, Cincinnati Reds, New York Highlanders, Brooklyn Dodgers and Boston Red Sox were among the early squads to
arrive. Whittington Park (1894) and later Majestic Park (1909) and Fogel Field (1912) were all built in Hot Springs specifically to host Major League teams.
</item 30>

<item 31>
Reese Court
Reese Court is a 6,000-seat multi-purpose arena in Cheney, Washington, on the campus of Eastern Washington University. It is home to the EWU Eagles basketball
team and replaced Eastern Washington Fieldhouse in 1975. It was the host venue of the 2004 Big Sky Conference men's basketball tournament, and is located
southwest of the football stadium, Roos Field.
</item 31>

<item 32>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team, and as the temporary home of the Los Angeles Rams of the
National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim, California, and is serving
as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood, California. The facility has a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL.
</item 32>

<item 33>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 33>

<item 34>
Bowling Green Ballpark
Bowling Green Ballpark was designed by architectural firm DLR Group. The outfield wall in Bowling Green Ballpark is unique in that it is concave in right-center
because of the shape of a pre-existing road behind the field. The large video board in right-center includes a 16-foot by 32-foot video screen. Embedded in the
left field wall is a 6-foot by 68-foot LED display board, behind which is a picnic area. There are two grass lawn seating areas- one in left-center and one at
the right field line. The kids play area boasts an inflatable customized with the Hot Rods' logo, a carousel, and a playground. The Reinhart Club is a bar
located on suite level directly behind home plate. Also on the suite level are 10 suites, the Hall of Fame suite, and a party deck, The Coca-Cola Deck.
</item 34>

<item 35>
Alan Roach
Alan Roach is an American sports announcer and radio personality. He currently is the public address announcer for the Minnesota Vikings, Colorado Avalanche,
and Colorado Rapids. Roach is also the voice of NFL events worldwide, and a public address announcer at 5 Olympic Games. He was the voice of the underground
train system in Denver International Airport. His announcing credits include 8 Super Bowls, 5 Olympic gold medal hockey games, and multiple All-Star games for
the National Football League, National Hockey League, and Major League Baseball.
</item 35>

<item 36>
Arena Football League
Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden
in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at
the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by
a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
</item 36>

<item 37>
History of the San Diego Chargers
The professional American football team the Los Angeles Chargers was founded in 1959 as a charter member of the American Football League. The team played the
1960 season in Los Angeles and moved to San Diego the following year, where they played from 1961 - 2016. The Chargers' returned to Los Angeles in 2017.
</item 37>

<item 38>
Kanthaugen Freestyle Arena
Venue planning started after Lillehammer was awarded the Olympics in 1988. In the bid, Kanthaugen had been envisaged as the site of the sliding center. In 1989,
the Lillehammer Olympic Organizing Committee (LOOC) proposed that the ski jumping hill and ski stadium instead be located there. Placing venues at Kanthaugen
was controversial, as it would result in permanent encroachments in the one of the town's main recreational areas. Ultimately, only the freestyle arena and ski
jump were placed at Kanthaugen, with the ski stadium placed further away from town. Kanthaugen Freestyle Arena was along with Lysgårdsbakken designed by Økaw
Arkitekter. The area development plan was passed in August 1991. The responsibility for construction originally rested on Lillehammer Municipality, but LOOC
took over responsibility in November 1991. The decision to include aerials in the Olympic program was made in October 1992.
</item 38>

<item 39>
New Haven, Connecticut
New Haven has a history of professional sports franchises dating back to the 19th century and has been the home to professional baseball, basketball, football,
hockey, and soccer teams—including the New York Giants of the National Football League from 1973 to 1974, who played at the Yale Bowl. Throughout the second
half of the 20th century, New Haven consistently had minor league hockey and baseball teams, which played at the New Haven Arena (built in 1926, demolished in
1972), New Haven Coliseum (1972–2002), and Yale Field (1928–present).
</item 39>

<item 40>
Cleveland Browns
The Cleveland Browns are a professional American football team based in Cleveland, Ohio. The Browns compete in the National Football League (NFL) as a member
club of the American Football Conference (AFC) North division. The Browns play their home games at FirstEnergy Stadium, which opened in 1999, with
administrative offices and training facilities in Berea, Ohio. The Browns' official colors are brown, orange and white. They are unique among the 32 member
franchises of the NFL in that they do not have a logo on their helmets and are the only team named after a specific person, original coach Paul Brown.
</item 40>

<item 41>
Los Angeles Kings
The Los Angeles Kings are a professional ice hockey team based in Los Angeles. They are members of the Pacific Division of the Western Conference of the
National Hockey League (NHL). The team was founded on June 5, 1967, after Jack Kent Cooke was awarded an NHL expansion franchise for Los Angeles on February 9,
1966, becoming one of the six teams that began play as part of the 1967 NHL expansion. The Kings played their home games at The Forum in Inglewood, California,
a suburb of Los Angeles, for thirty - two years, until they moved to the Staples Center in Downtown Los Angeles at the start of the 1999 -- 2000 season.
</item 41>

<item 42>
Atlanta Falcons
The Falcons moved into their new home, the Mercedes - Benz Stadium, this season. Their first game ever played at the new stadium was a preseason loss to the
Arizona Cardinals. The first regular season game at the new stadium was a rematch of the 2016 -- 17 NFC Championship, with Atlanta defeating Green Bay 34 -- 23.
Their first loss of the season was a 23 -- 17 home defeat to the Buffalo Bills in week 4. The team returned to the playoffs with a 10 - 6 record (albeit with a
third - place finish in the NFC South). The Falcons defeated the Los Angeles Rams 26 - 13 in the Wild Card round, but their 2017 season came to an end a week
later in the Divisional Playoff round at the hands of the eventual Super Bowl champion Philadelphia Eagles 15 - 10.
</item 42>

<item 43>
A League of Their Own
In 1988, Dottie Hinson (Geena Davis) attends the opening of the new All - American Girls Professional Baseball League (AAGPBL) exhibit at the Baseball Hall of
Fame. She sees many of her former teammates and friends, prompting a flashback to 1943.
</item 43>

<item 44>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
</item 44>

<item 45>
Varden Kunstgress
Varden Kunstgress Field is located in Bergen, Norway, and is currently home to the NoAFF's Bergen Storm, as well as the football (soccer) teams Bergen Sparta
and Fyllingen Kvinner.
</item 45>

<item 46>
Gerry Morielli
In 1978, Morielli signed with the Houston Hurricane of the North American Soccer League. He would play three seasons with the Hurricane. In the fall of 1978, he
began his indoor career with the Houston Summit of the Major Indoor Soccer League. The Summit drew most of its roster from the Hurricane. After two seasons with
the Summit, Morielli moved to the Baltimore Blast for one season before finishing his career with the Hartford Hellions.
</item 46>

<item 47>
Super Bowl XIV
Super Bowl XIV was an American football game between the National Football Conference (NFC) champion Los Angeles Rams and the American Football Conference (AFC)
champion Pittsburgh Steelers to decide the National Football League (NFL) champion for the 1979 season. The Steelers defeated the Rams by the score of 31–19,
becoming the first team to win four Super Bowls. The game was played on January 20, 1980, at the Rose Bowl in Pasadena, California, and was attended by a Super
Bowl record 103,985 spectators. This also became the first Super Bowl where the game was coincidentally played in the home market of one of the participants, as
Pasadena is about northeast of Downtown Los Angeles. It was the last time the Rams made the Super Bowl while based in Los Angeles until LIII in 2018.
</item 47>

<item 48>
History of the Los Angeles Rams
The Los Angeles Rams are a professional American football team that play in the National Football League (NFL). The Rams franchise was founded in 1936 as the
Cleveland Rams in the short - lived second American Football League before joining the NFL the next year. In 1946, the franchise moved to Los Angeles. The Rams
franchise remained in the metro area until 1994, when they moved to St. Louis, and were known as the St. Louis Rams from 1995 to 2015. The Rams franchise
returned to Los Angeles in 2016. This article chronicles the franchise's history during their time in Los Angeles, from playing at the Los Angeles Memorial
Coliseum between 1946 and 1979, to playing at Anaheim Stadium (now known as Angel Stadium of Anaheim) in Anaheim from 1980 to 1994, and its return to Southern
California beginning with the 2016 season.
</item 48>

<item 49>
Sports in the United States
Sports in the United States are an important part of American culture. Based on revenue, the four major professional sports leagues in the United States are
Major League Baseball (MLB), the National Basketball Association (NBA), the National Football League (NFL), and the National Hockey League (NHL). The market for
professional sports in the United States is roughly $69 billion, roughly 50% larger than that of all of Europe, the Middle East, and Africa combined. Major
League Soccer (MLS) is sometimes included in a ``top five ''of leagues of the country. All four enjoy wide - ranging domestic media coverage and are considered
the preeminent leagues in their respective sports in the world, although American football does not have a substantial following in other nations. Three of
those leagues have teams that represent Canadian cities, and all four are the most financially lucrative sports leagues of their sport. American football is the
most popular sport in the United States followed by basketball, baseball, and soccer. Tennis, golf, wrestling, auto racing, arena football, field lacrosse, box
lacrosse and volleyball are also popular sports in the country.
</item 49>

<item 50>
Sacramento Kings
The Sacramento Kings are an American professional basketball team based in Sacramento, California. The Kings compete in the National Basketball Association
(NBA) as a member of the Western Conference's Pacific Division. The Kings are the only team in the major professional North American sports leagues located in
Sacramento. The team plays its home games at the Golden 1 Center.
</item 50>

<item 51>
Nottingham Forest F.C.
Forest were founder members of the Football Alliance in 1889 before joining the Football League in 1892. They have since mostly competed in the top two League
tiers except five seasons in the third tier. Forest won the FA Cup in 1898 and 1959. Their most successful period was in the management reign of Brian Clough
and Peter Taylor between 1976 and 1982. With Forest they won the 1977 -- 78 Football League title followed by the 1979 and 1980 European Cups. They also won two
Football League Cups at Forest together. After Taylor left Clough won two more League Cups and two Full Members Cups.
</item 51>

<item 52>
Jim McIntyre (basketball)
Reverend James McIntyre (1927 – December 10, 2005) was an American basketball player for the University of Minnesota from 1945–46 to 1948–49. A native of
Minneapolis, Minnesota, he led Patrick Henry High School to two state championships before becoming a two-time consensus All-American at Minnesota. McIntyre is
recognized as being the University of Minnesota's first true "big man." Standing at and playing the center position, he was especially large for players of the
late 1940s era. During his career, he was a two-time First Team All-Big Ten Conference and one-time Second Team All-Big Ten selection. McIntyre scored
1,223 points and had set a then-single season Minnesota scoring record of 360 points.
</item 52>

<item 53>
Southern Football League
For the 1979–80 season, thirteen Premier Division clubs joined the newly formed Alliance Premier League. The Premier Division and Division One were subsequently
merged, and two regional divisions formed.
</item 53>

<item 54>
Buffalo Braves
The Buffalo Braves were an American professional basketball franchise based in Buffalo, New York. The Braves competed in the National Basketball Association
(NBA) as a member club of the league's Eastern Conference Atlantic Division from 1970 until 1978. In 1978, Braves owner John Y. Brown Jr. swapped franchises
with then - Boston Celtics owner Irv Levin, who then moved the team to San Diego, where it was renamed the San Diego Clippers. The franchise moved to Los
Angeles in 1984, and is now known as the Los Angeles Clippers.
</item 54>

<item 55>
Los Angeles Lakers
The Los Angeles Lakers are an American professional basketball team based in Los Angeles. The Lakers compete in the National Basketball Association (NBA), as a
member of the league's Western Conference in the Pacific Division. The Lakers play their home games at Staples Center, an arena shared with the NBA's Los
Angeles Clippers, the Los Angeles Sparks of the Women's National Basketball Association, and the Los Angeles Kings of the National Hockey League. The Lakers are
one of the most successful teams in the history of the NBA, and have won 16 NBA championships, the second-most behind the Boston Celtics.
</item 55>

<item 56>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 56>

<item 57>
Astrodome
On Opening Day, April 9, 1965, a sold - out crowd of 47,879 watched an exhibition game between the Houston Astros and the New York Yankees. President Lyndon B.
Johnson and his wife Lady Bird were in attendance, as well as Texas Governor John Connally and Houston Mayor Louie Welch. Governor Connally tossed out the first
ball for the first game ever played indoors. Dick ``Turk ''Farrell of the Astros threw the first pitch. Mickey Mantle had both the first hit (a single) and the
first home run in the Astrodome. The Astros beat the Yankees that night, 2 - 1.
</item 57>

<item 58>
Hanover
Hannover 96 (nickname Die Roten or 'The Reds') is the top local football team that plays in the Bundesliga top division. Home games are played at the HDI-Arena,
which hosted matches in the 1974 and 2006 World Cups and the Euro 1988. Their reserve team Hannover 96 II plays in the fourth league. Their home games were
played in the traditional Eilenriedestadium till they moved to the HDI Arena due to DFL directives. Arminia Hannover is another very traditional soccer team in
Hanover that has played in the first league for years and plays now in the Niedersachsen-West Liga (Lower Saxony League West). Home matches are played in the
Rudolf-Kalweit-Stadium.
</item 58>

<item 59>
Green Bay Packers
The Green Bay Packers is a professional American football team based in Green Bay, Wisconsin. The Packers compete in the National Football League (NFL) as a
member club of the league's National Football Conference (NFC) North division. It is the third - oldest franchise in the NFL, dating back to 1919, and is the
only non-profit, community - owned major league professional sports team based in the United States. Home games have been played at Lambeau Field since 1957.
</item 59>

<item 60>
Fleur-de-lis
The fleur - de-lis is used by a number of sports teams, especially when it echoes a local flag. This is true with the former Quebec Nordiques National Hockey
League team and the former Montreal Expos Major League Baseball team, the Serie A team Fiorentina, the Bundesliga side SV Darmstadt 98 (also known as Die Lilien
-- The Lilies), the Major League Soccer team the Montreal Impact, the sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League, the
Rugby League team Wakefield Trinity Wildcats and the NPSL team Detroit City FC. Marc - André Fleury, a Canadian ice hockey goaltender, has a fleur - de-lis logo
on his mask. The UFC Welterweight Champion from 2006 to 2013, Georges St - Pierre, has a tattoo of the fleur - de-lis on his right calf. The IT University of
Copenhagen's soccer team ITU F.C. has it in their logo. France used the symbol in the official emblem on the 2019 FIFA Women's World Cup
</item 60>

<item 61>
Exhibition game
The Arena Football League briefly had a two-game exhibition season in the early 2000s, a practice that ended in 2003 with a new television contract. Exhibition
games outside of a structured season are relatively common among indoor American football leagues; because teams switch leagues frequently at that level of
play, it is not uncommon to see some of the smaller leagues schedule exhibition games against teams that are from another league, about to join the league as a
probational franchise, or a semi-pro outdoor team to fill holes in a schedule.
</item 61>

<item 62>
Cleveland Browns
Since resuming operations in 1999, the Browns have struggled to find success. They have had only two winning seasons (in 2002 and 2007), one playoff appearance
(2002), and no playoff wins. The franchise has also been noted for a lack of stability with quarterbacks, having started 28 players in the position since 1999.
Through the end of the 2017 season, the Browns' win -- loss record since returning to the NFL in 1999 is 88 -- 216. In 2017, the Browns became only the second
team in league history to finish a season with an 0 -- 16 record, joining the 2008 Detroit Lions, and after the Buffalo Bills broke their 17 - year playoff
drought in 2017, the Browns now also hold the longest active playoff drought in the NFL, at 15 seasons.
</item 62>

<item 63>
Utah Jazz
The Utah Jazz are an American professional basketball team based in Salt Lake City, Utah. The Jazz compete in the National Basketball Association (NBA) as a
member club of the league's Western Conference Northwest Division. Since 1991, the team has played its home games at Vivint Smart Home Arena. The franchise
began play in 1974 as the New Orleans Jazz (as a tribute to New Orleans' history of originating Jazz music), an expansion team based in New Orleans; the Jazz
moved to Salt Lake City in 1979.
</item 63>

<item 64>
Arkansas Razorbacks football
The Arkansas Razorbacks football program represents the University of Arkansas, located in Fayetteville, Arkansas, in the sport of American football. The
Razorbacks compete in the Football Bowl Subdivision (FBS) of the National Collegiate Athletic Association (NCAA) and the Western Division of the Southeastern
Conference (SEC). The program has 1 claimed national championship awarded by the Football Writers Association of America (FWAA) and Helms Athletic Foundation
(HAF) in 1964, 1 unclaimed national championship awarded by the Foundation for the Analysis of Competitions and Tournaments (FACT) in 1977, 13 conference
championships, 45 All - Americans, and an all - time record of 701 -- 475 -- 40. The Razorbacks are the 23rd - ranked team in college football history by total
number of wins. Home games are played at locations on or near the two largest campuses of the University of Arkansas System: Donald W. Reynolds Razorback
Stadium in Fayetteville, and War Memorial Stadium in Little Rock.
</item 64>

<item 65>
History of Indian football
Football was introduced to India by British soldiers in the mid-nineteenth century. It spread because of the efforts of Nagendra Prasad Sarbadhikari. In 1888
the Durand Cup was founded by then India's Foreign Secretary, Mortimer Durand at Simla, India. The Durand Cup is the third oldest football competition behind
the FA Cup and the Scottish Cup. It was initiated, as a recreation for British troops stationed in India. Royal Scots Fusiliers won the first edition of the cup
by beating Highland Light Infantry 2 -- 1 in the Final. In 1893 the IFA Shield was founded as the fourth oldest trophy in the world. Calcutta, then capital of
British India, soon became the hub of Indian football. Sarada FC was the oldest Indian football club.
</item 65>

<item 66>
List of winless seasons
A winless season is a regular season in which a sports team fails to win any of their games. The antithesis of a perfect season, this ignominy has been suffered
twelve times in professional American football, six times in arena football, three times in professional Canadian football, once each in American professional
lacrosse and box lacrosse, more than twenty - five times in major Australian football leagues, thirteen times in top - level rugby league, at least twice in top
- level rugby union, and twice in English county cricket.
</item 66>

<item 67>
Super Bowl LV
Super Bowl LV, the 55th Super Bowl and the 51st modern - era National Football League (NFL) championship game, will decide the league champion for the 2020
season. The game is scheduled to be played on February 7, 2021 in Tampa, Florida (with the exact date pending potential changes to the NFL calendar). This will
be the fifth Super Bowl hosted by the Tampa area, with the last one being Super Bowl XLIII in 2009, and the third one held at Raymond James Stadium. The game
will be televised nationally by NBC. It will be the third time that the Super Bowl is in the same state in back to back years with Super Bowl LIV taking place
at Hard Rock Stadium in Miami Gardens, Florida.
</item 67>

<item 68>
Minnesota Vikings
Since the team's first season in 1961, the Vikings have had one of the highest winning percentages in the NFL. As of 2017, they have won at least three games in
every season except in 1962, and are one of only six NFL teams to win at least 15 games in a regular season. The Vikings have won one NFL Championship, in 1969,
before the league's merger with the American Football League (AFL). Since the league merger in 1970, they have qualified for the playoffs 27 times, third-most
in the league. The team has played in Super Bowls IV, VIII, IX, and XI, though failing to win any of them. In addition, they have lost in their last six NFC
Championship Game appearances since 1978. The team currently has 14 members in the Pro Football Hall of Fame.
</item 68>

<item 69>
Exhibition game
However, from 1971 to 1975, NBA teams played preseason exhibitions against American Basketball Association teams. In the early days of the NBA, league clubs
sometimes challenged the legendary barnstorming Harlem Globetrotters, with mixed success. The NBA has played preseason games in Europe and Asia. In the 2006 and
2007 seasons, the NBA and the primary European club competition, the Euroleague, conducted a preseason tournament featuring two NBA teams and the finalists from
that year's Euroleague.[citation needed] In the 1998-99 and 2011-12 seasons, teams were limited to only two preseason games due to lockouts.
</item 69>

<item 70>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 70>

<item 71>
Southern California
Professional sports teams in Southern California include teams from the NFL (Los Angeles Rams, San Diego Chargers); NBA (Los Angeles Lakers, Los Angeles
Clippers); MLB (Los Angeles Dodgers, Los Angeles Angels of Anaheim, San Diego Padres); NHL (Los Angeles Kings, Anaheim Ducks); and MLS (LA Galaxy).
</item 71>

<item 72>
History of the Jacksonville Jaguars
The history of the Jacksonville Jaguars, an American football team in the National Football League (NFL), formally dates to November 30, 1993, when the NFL
awarded Jacksonville, Florida the expansion franchise that became the Jacksonville Jaguars. The Jaguars, along with the Carolina Panthers, started play in the
1995 NFL season as expansion teams.
</item 72>

<item 73>
Forbes' list of the most valuable sports teams
The world's most valuable sports teams, as ranked annually by the American magazine Forbes, include teams from association football, American football,
baseball, and basketball. National Football League franchise Dallas Cowboys, valued at $4.2 billion, was named the world's most valuable sports team of 2017,
becoming the first non-association football team to top Forbes' ranking since its inception in 2010. English club Manchester United (2010 -- 12) and Spanish
club Real Madrid (2013 -- 15) have previously each been named the most valuable team three times.
</item 73>

<item 74>
Sam Fletcher (soccer)
Sam Fletcher (1890 in Manchester, England – 22 January 1972 in Cranston, Rhode Island) was an English football (soccer) full back who played professionally in
England, Canada and the United States. He later coached the Brown University soccer team.
</item 74>

<item 75>
Al Michaels (American football)
After attending Ohio State University, he joined the Akron Pros of the National Football League, and played a total of 14 games for the team in the 1923 and
1924 seasons, earning first-team All-Pro honors in 1923. In 1925, he played for the Cleveland Bulldogs, appearing in all 14 of the team's contests. The
following year, Michaels joined the Cleveland Panthers of the new American Football League and appeared in all five games the team played before folding.
</item 75>

<item 76>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 76>

<item 77>
Durham Bulls
The Durham Bulls are a professional minor league baseball team that currently plays in the International League. The Bulls play their home games at Durham Bulls
Athletic Park in the downtown area of Durham, North Carolina. Durham Bulls Athletic Park is often called the "DBAP" or "D-Bap". The Bulls are the Triple-A
affiliate of the Tampa Bay Rays. Established in 1902 as the Durham Tobacconists and disbanded many times over the years, the Bulls became internationally famous
following the release of the 1988 movie "Bull Durham" starring Kevin Costner, Tim Robbins, and Susan Sarandon.
</item 77>

<item 78>
Exhibition game
Several MLB teams used to play regular exhibition games during the year against nearby teams in the other major league, but regular-season interleague play has
made such games unnecessary. The two Canadian MLB teams, the Toronto Blue Jays of the American League and the Montreal Expos of the National League, met
annually to play the Pearson Cup exhibition game; this tradition ended when the Expos moved to Washington DC for the 2005 season. Similarly, the New York
Yankees played in the Mayor's Trophy Game against various local rivals from 1946 to 1983.
</item 78>

<item 79>
Super Bowl XXXVII
Super Bowl XXXVII was an American football game between the American Football Conference (AFC) champion Oakland Raiders and the National Football Conference
(NFC) champion Tampa Bay Buccaneers to decide the National Football League (NFL) champion for the 2002 season. The Buccaneers defeated the Raiders by the score
of 48 -- 21, tied with Super Bowl XXXV for the seventh largest Super Bowl margin of victory, and winning their first ever Super Bowl. The game, played on
January 26, 2003 at Qualcomm Stadium in San Diego, California, was the sixth Super Bowl to be held a week after the conference championship games (XVII, XXV,
XXVIII, XXXIV, and XXXVI). It was also the last Super Bowl played in the month of January. Super Bowl XXXVI was the first to be played in February, due to the
NFL postponing games for a week after the September 11 attacks. Starting with Super Bowl XXXVIII in 2004, the Super Bowl has been permanently played in
February. This was the last Super Bowl until Super Bowl 50 to take place in California.
</item 79>

<item 80>
Richmond Arena
It served as the site of basketball games for the Spiders from 1954 through 1971, and was a "regional" home of the Virginia Squires of the American Basketball
Association during their first year in the Commonwealth. It also served as the site of the Southern Conference men's basketball championship tournament from
1955 through 1963. In addition to basketball, the 5,152-seat arena also played host to numerous exhibitions, concerts and professional wrestling and boxing
events. The largest crowd to ever see an event in the building was 6,022 for a Harlem Globetrotters game in 1955.
</item 80>

<item 81>
Lambeau Field
Lambeau Field is an outdoor athletic stadium in the north central United States, located in Green Bay, Wisconsin. The home field of the Green Bay Packers of the
National Football League (NFL), it opened in 1957 as City Stadium, replacing the original City Stadium at East High School as the Packers' home field.
Informally known as New City Stadium for its first eight seasons, it was renamed in August 1965 in memory of Packers founder, player, and long-time head coach,
Curly Lambeau, who had died two months earlier.
</item 81>

<item 82>
Cleveland Indians
The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club
of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in
Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along
with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all
30 current Major League teams.
</item 82>

<item 83>
Everton F.C.
The club also owned and operated a professional basketball team, by the name of Everton Tigers, who compete in the elite British Basketball League. The team was
launched in the summer of 2007 as part of the clubs' Community programme, and play their home games at the Greenbank Sports Academy. The team was an amalgam of
the Toxteth Tigers community youth programme which started in 1968. The team quickly became one of the most successful in the league winning the BBL Cup in 2009
and the play-offs in 2010. However Everton withdrew funding before the 2010–11 season and the team was re launched as the Mersey Tigers.
</item 83>

<item 84>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team of the Pac - 12 Conference. It is also the temporary home of
the Los Angeles Rams of the National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim,
and is serving as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood. The facility had a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL. USC, which operates and
manages the Coliseum, began a major renovation of the stadium in early 2018. During the renovation project the seating capacity will be 78,467. Once USC
completes the renovation in 2019, the seating capacity will be 77,500.
</item 84>

<item 85>
2001–02 WCHL season
The 2001-02 West Coast Hockey League season was the seventh season of the West Coast Hockey League, a North American minor professional league. Eight teams
participated in the regular season, and the Fresno Falcons were the league champions.
</item 85>

<item 86>
Exhibition game
It also used to be commonplace to have a team play an exhibition against Minor League affiliates during the regular season, but worries of injuries to players,
along with travel issues, have made this very rare. Exhibitions between inter-city teams in different leagues, like Chicago's Crosstown Classic and New York's
Subway Series which used to be played solely as exhibitions for bragging rights are now blended into interleague play. The annual MLB All-Star Game, played in
July between players from AL teams and players from NL teams, was long considered an exhibition match, but as of 2003 this status was questioned because the
league whose team wins the All-Star game has been awarded home field advantage for the upcoming World Series.
</item 86>

<item 87>
Huntsville Rockets
The Huntsville Rockets were a professional American football team based in Huntsville, Alabama, from 1962 through 1966. They played their home games at
Goldsmith–Schiffman Field.
</item 87>

<item 88>
Sports in the United States
The most popular team sports in the United States are American football, basketball, baseball / softball, ice hockey, and soccer (association football). All
five of these team sports are popular with fans, are widely watched on television, have a fully professional league, are played by millions of Americans, enjoy
varsity status at many Division I colleges, and are played in high schools throughout the country.
</item 88>

<item 89>
Winston Foster
Born in South Yardley, Birmingham, Foster joined Birmingham City as a junior, making his first team debut at the age of 19 as a full back. For the next three
seasons he played occasionally for the first team either at full back or as Trevor Smith's deputy at centre-half, most notably in the first leg of the 1961
Inter-Cities Fairs Cup Final against A.S. Roma. When Smith sustained the injury that resulted in him leaving the club, Foster took over at centre half and kept
his place for another couple of seasons. He was used less frequently in his last two years at the club, and spent three months on loan at Crewe Alexandra before
making a permanent move to Plymouth Argyle where he ended his Football League career. He went on to play for Chelmsford City and Bromsgrove Rovers, and spent
one season as Bromsgrove's assistant manager.
</item 89>

<item 90>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 90>

<item 91>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 91>

<item 92>
American football
American football Larry Fitzgerald (in blue) catches a pass while Cortland Finnegan (in red) plays defense at the 2009 Pro Bowl. Highest governing body IFAF
Nicknames Football gridiron First played November 6, 1869 New Brunswick, New Jersey, United States (Princeton vs. Rutgers) Characteristics Contact Full -
contact Team members 11 (both teams may freely substitute players between downs) Type Team sport ball game Equipment Football (leather prolate spheroid)
Football helmet Pads (shoulder and knee) Venue Football field (rectangular: 120 yards long, 53 1 / 3 yards wide) Glossary Glossary of American football Presence
Country or region Worldwide (most prominent in North America, Europe, and Japan) Olympic No (demonstrated at the 1932 Summer Olympics) World Games Yes
(invitational sport at 2005 and 2017 Games).
</item 92>

<item 93>
New Orleans Saints
The New Orleans Saints are a professional American football team based in New Orleans, Louisiana. The Saints currently compete in the National Football League
(NFL) as a member of the league's National Football Conference (NFC) South division. The team was founded by John W. Mecom Jr., David Dixon and the city of New
Orleans. The Saints began play in Tulane Stadium in 1967.
</item 93>

<item 94>
Cleveland Bulldogs
The Cleveland Bulldogs were a team that played in Cleveland, Ohio in the National Football League. They were originally called the Indians in 1923, not to be
confused with the Cleveland Indians NFL franchise in 1922. However, after team owner Samuel Deutsch purchased the Canton Bulldogs in 1924, he merged the Canton
team with his Indians and renamed his franchise the Cleveland Bulldogs. The Canton Bulldogs remained a part of the team until 1925, when they were sold back to
Canton. The Cleveland Bulldogs played in the NFL until 1928 when they were relocated to Detroit and became the Detroit Wolverines. The team was later
incorporated into the New York Giants in 1929. The Cleveland Bulldogs won the 1924 NFL championship.
</item 94>

<item 95>
1942–43 AHL season
The 1942–43 AHL season was the seventh season of the American Hockey League. Seven teams played 56 games each in the schedule, while an eighth team, the New
Haven Eagles ceased operations 32 games into the season, in January 1943. The Buffalo Bisons won the F. G. "Teddy" Oke Trophy as the Western Division champions,
and their first Calder Cup as league champions.
</item 95>

<item 96>
Super Bowl XXXII
Super Bowl XXXII was an American football game played between the National Football Conference (NFC) champion Green Bay Packers (who were defending their Super
Bowl XXXI championship) and the American Football Conference (AFC) champion Denver Broncos to decide the National Football League (NFL) champion for the 1997
season. The Broncos defeated the Packers by the score of 31–24. The game was played on January 25, 1998 at Qualcomm Stadium in San Diego, California, the second
time that the Super Bowl was held in that city. Super Bowl XXXII also made Qualcomm Stadium the only stadium in history to have the Super Bowl and the World
Series in the same year.
</item 96>

<item 97>
Los Angeles Lakers
The Los Angeles Lakers are an American professional basketball team based in Los Angeles. The Lakers compete in the National Basketball Association (NBA), as a
member of the league's Western Conference in the Pacific Division. The Lakers play their home games at Staples Center, an arena shared with the NBA's Los
Angeles Clippers, the Los Angeles Sparks of the Women's National Basketball Association, and the Los Angeles Kings of the National Hockey League. The Lakers are
one of the most successful teams in the history of the NBA, and have won 16 NBA championships (11 in Los Angeles), their most recent being in 2010.
</item 97>

<item 98>
Thomas D'Alesandro Stadium
Thomas D'Alesandro Stadium, known as Kiryat Haim Stadium, is a multi-purpose stadium in Kiryat Haim, Israel. It is currently used mostly for football matches
and is the home stadium of Hapoel Haifa's youth teams. It used to be home to the first teams of Hapoel as well as Maccabi Haifa, but was replaced by Kiryat
Eliezer Stadium in 1955.
</item 98>

<item 99>
Lincoln Financial Field
Lincoln Financial Field is the home stadium of the National Football League's champions Philadelphia Eagles and the Temple Owls football team of Temple
University. It has a seating capacity of 69,176. It is located in South Philadelphia on Pattison Avenue between 11th and South Darien streets, also alongside I
- 95 as part of the South Philadelphia Sports Complex. Many locals refer to the stadium simply as ``The Linc ''.
</item 99>

<item 100>
David Bascome
David Bascome started his First Division soccer career at the age of 16 with North Village Rams in Bermuda. At 20 years of age, he signed his first professional
contract with the Harrisburg Heat of the National Professional Soccer League, USA. After 13 seasons of professional indoor soccer, Bascome won his first
Championship during his 2003–2004 campaign with the Baltimore Blast.
</item 100>
=== END ITEM id=1a377016a005fe04 ===
