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

=== ITEM id=2f99b8b335765b45 ===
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
Event Center Arena
Annually, the Event Center hosts the FIRST Robotics Competition Silicon Valley Regional. The San Jose State University Career Center also uses the arena to host
its fall and spring career fairs, which generally feature hundreds of potential employers for students of San José State University.
</item 1>

<item 2>
History of the Philadelphia Eagles
The 1940s would prove a tumultuous and ultimately triumphant decade for the young club. In 1940, the team moved from Philadelphia Municipal Stadium to Shibe
Park. Lud Wray's half - interest in the team was purchased by Art Rooney, who had just sold the Pittsburgh Steelers to Alexis Thompson. Soon thereafter, Bell /
Rooney and Thompson swapped franchises, but not teams. Bell / Rooney's entire Eagles' corporate organization, including most of the players, moved to Pittsburgh
(The Steelers' corporate name remained ``Philadelphia Football Club, Inc. ''until 1945) and Thompson's Steelers moved to Philadelphia, leaving only the team
nicknames in their original cities. Since NFL franchises are territorial rights distinct from individual corporate entities, the NFL does not consider this a
franchise move and considers the current Philadelphia Eagles as a single unbroken entity from 1933. (1)
</item 2>

<item 3>
New York City
New York City is home to the headquarters of the National Football League, Major League Baseball, the National Basketball Association, the National Hockey
League, and Major League Soccer. The New York metropolitan area hosts the most sports teams in these five professional leagues. Participation in professional
sports in the city predates all professional leagues, and the city has been continuously hosting professional sports since the birth of the Brooklyn Dodgers in
1882. The city has played host to over forty major professional teams in the five sports and their respective competing leagues, both current and historic. Four
of the ten most expensive stadiums ever built worldwide (MetLife Stadium, the new Yankee Stadium, Madison Square Garden, and Citi Field) are located in the New
York metropolitan area. Madison Square Garden, its predecessor, as well as the original Yankee Stadium and Ebbets Field, are some of the most famous sporting
venues in the world, the latter two having been commemorated on U.S. postage stamps.
</item 3>

<item 4>
Cleveland Browns
The Cleveland Browns are a professional American football team based in Cleveland, Ohio. The Browns compete in the National Football League (NFL) as a member
club of the American Football Conference (AFC) North division. The Browns play their home games at FirstEnergy Stadium, which opened in 1999, with
administrative offices and training facilities in Berea, Ohio. The Browns' official colors are brown, orange and white. They are unique among the 32 member
franchises of the NFL in that they do not have a logo on their helmets and are the only team named after a specific person, original coach Paul Brown.
</item 4>

<item 5>
Minnesota Vikings
Since the team's first season in 1961, the Vikings have had one of the highest winning percentages in the NFL. As of 2017, they have won at least three games in
every season except in 1962, and are one of only six NFL teams to win at least 15 games in a regular season. The Vikings have won one NFL Championship, in 1969,
before the league's merger with the American Football League (AFL). Since the league merger in 1970, they have qualified for the playoffs 27 times, third-most
in the league. The team has played in Super Bowls IV, VIII, IX, and XI, though failing to win any of them. In addition, they have lost in their last six NFC
Championship Game appearances since 1978. The team currently has 14 members in the Pro Football Hall of Fame.
</item 5>

<item 6>
Cleveland Bulldogs
The Cleveland Bulldogs were a team that played in Cleveland, Ohio in the National Football League. They were originally called the Indians in 1923, not to be
confused with the Cleveland Indians NFL franchise in 1922. However, after team owner Samuel Deutsch purchased the Canton Bulldogs in 1924, he merged the Canton
team with his Indians and renamed his franchise the Cleveland Bulldogs. The Canton Bulldogs remained a part of the team until 1925, when they were sold back to
Canton. The Cleveland Bulldogs played in the NFL until 1928 when they were relocated to Detroit and became the Detroit Wolverines. The team was later
incorporated into the New York Giants in 1929. The Cleveland Bulldogs won the 1924 NFL championship.
</item 6>

<item 7>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 7>

<item 8>
Arena Football League
Plans for arena football were put on hold in 1982 as the United States Football League was launched. Foster left the NFL to accept a position in the USFL. He
eventually became executive vice-president with the Chicago Blitz, where he returned to his concept of arena football. In 1983, he began organizing the test
game in his spare time from his job with the Blitz. By 1985, the USFL had ceased football operations and he began devoting all his time to arena football, and
on April 27, 1986, his concept was realized when the test game was played.
</item 8>

<item 9>
Lincoln Financial Field
Lincoln Financial Field is the home stadium of the National Football League's champions Philadelphia Eagles and the Temple Owls football team of Temple
University. It has a seating capacity of 69,176. It is located in South Philadelphia on Pattison Avenue between 11th and South Darien streets, also alongside I
- 95 as part of the South Philadelphia Sports Complex. Many locals refer to the stadium simply as ``The Linc ''.
</item 9>

<item 10>
Hamburg Sea Devils
The Hamburg Sea Devils were an American football team that played in NFL Europa from 2005 to 2007. They played their home games at Hamburg's Volksparkstadion
(also home to the German football team Hamburger SV). They played their first game on 2 April 2005 losing 24–23 to the Cologne Centurions (who were the newest
NFL Europe franchise before the Sea Devils). The Sea Devils' first win came in Week 3 of the 2005 season, with a 31–24 home victory over the then-struggling
Rhein Fire.
</item 10>

<item 11>
Alan Roach
Alan Roach is an American sports announcer and radio personality. He currently is the public address announcer for the Minnesota Vikings, Colorado Avalanche,
and Colorado Rapids. Roach is also the voice of NFL events worldwide, and a public address announcer at 5 Olympic Games. He was the voice of the underground
train system in Denver International Airport. His announcing credits include 8 Super Bowls, 5 Olympic gold medal hockey games, and multiple All-Star games for
the National Football League, National Hockey League, and Major League Baseball.
</item 11>

<item 12>
American football
American football Larry Fitzgerald (in blue) catches a pass while Cortland Finnegan (in red) plays defense at the 2009 Pro Bowl. Highest governing body IFAF
Nicknames Football gridiron First played November 6, 1869 New Brunswick, New Jersey, United States (Princeton vs. Rutgers) Characteristics Contact Full -
contact Team members 11 (both teams may freely substitute players between downs) Type Team sport ball game Equipment Football (leather prolate spheroid)
Football helmet Pads (shoulder and knee) Venue Football field (rectangular: 120 yards long, 53 1 / 3 yards wide) Glossary Glossary of American football Presence
Country or region Worldwide (most prominent in North America, Europe, and Japan) Olympic No (demonstrated at the 1932 Summer Olympics) World Games Yes
(invitational sport at 2005 and 2017 Games).
</item 12>

<item 13>
Atlanta Falcons
The Falcons moved into their new home, the Mercedes - Benz Stadium, this season. Their first game ever played at the new stadium was a preseason loss to the
Arizona Cardinals. The first regular season game at the new stadium was a rematch of the 2016 -- 17 NFC Championship, with Atlanta defeating Green Bay 34 -- 23.
Their first loss of the season was a 23 -- 17 home defeat to the Buffalo Bills in week 4. The team returned to the playoffs with a 10 - 6 record (albeit with a
third - place finish in the NFC South). The Falcons defeated the Los Angeles Rams 26 - 13 in the Wild Card round, but their 2017 season came to an end a week
later in the Divisional Playoff round at the hands of the eventual Super Bowl champion Philadelphia Eagles 15 - 10.
</item 13>

<item 14>
Super Bowl
The NFL owners meet to make a selection on the site, usually three to five years prior to the event. In 2007, NFL commissioner Roger Goodell suggested that a
Super Bowl might be played in London, perhaps at Wembley Stadium. The game has never been played in a region that lacks an NFL franchise; seven Super Bowls have
been played in Los Angeles, but none were held there in the 21 - year period when the league had no team in the area. New Orleans, the site of the 2013 Super
Bowl, invested more than $1 billion in infrastructure improvements in the years leading up to the game.
</item 14>

<item 15>
Los Angeles Lakers
The Los Angeles Lakers are an American professional basketball team based in Los Angeles. The Lakers compete in the National Basketball Association (NBA), as a
member of the league's Western Conference in the Pacific Division. The Lakers play their home games at Staples Center, an arena shared with the NBA's Los
Angeles Clippers, the Los Angeles Sparks of the Women's National Basketball Association, and the Los Angeles Kings of the National Hockey League. The Lakers are
one of the most successful teams in the history of the NBA, and have won 16 NBA championships (11 in Los Angeles), their most recent being in 2010.
</item 15>

<item 16>
Sports in the New York metropolitan area
At Madison Square Garden, New Yorkers can watch the New York Knicks play NBA basketball, while the New York Liberty play in the WNBA. The Barclays Center in
Brooklyn is home to the Brooklyn Nets NBA basketball team. The Nets began playing in Brooklyn in 2012, the first major professional sports team to play in the
historic borough in half a century. Before the merger of the defunct American Basketball Association with the NBA during the 1976 -- 1977 season, the New York
Nets, who shared the same home stadium (Nassau Veterans Memorial Coliseum) on Long Island with the NHL's New York Islanders, were a two - time champion in the
ABA and starred the famous Hall of Fame forward Julius Erving. During the first season of the merger (1976 -- 77), the Nets continued to play on Long Island,
although Erving's contract had by then been sold to the Philadelphia 76ers. The Nets transferred to New Jersey then next season and became known as the New
Jersey Nets, and later moved to Brooklyn prior to the 2012 -- 2013 NBA season.
</item 16>

<item 17>
Pittsburgh Condors
The Pittsburgh Condors were a professional basketball team in the original American Basketball Association. Originally called the Pittsburgh Pipers, they were a
charter franchise of the ABA and captured the first league title. The team played their home games in Pittsburgh's Civic Arena.
</item 17>

<item 18>
Utah Jazz
The Utah Jazz are an American professional basketball team based in Salt Lake City, Utah. The Jazz compete in the National Basketball Association (NBA) as a
member club of the league's Western Conference Northwest Division. Since 1991, the team has played its home games at Vivint Smart Home Arena. The franchise
began play in 1974 as the New Orleans Jazz (as a tribute to New Orleans' history of originating Jazz music), an expansion team based in New Orleans; the Jazz
moved to Salt Lake City in 1979.
</item 18>

<item 19>
Washington Capitals
The Washington Capitals are a professional ice hockey team based in Washington, D.C. They are members of the Metropolitan Division of the Eastern Conference of
the National Hockey League (NHL). The Capitals are owned by Monumental Sports & Entertainment, headed by Ted Leonsis. From 1974 to 1997 the Capitals played
their home games at the Capital Centre, in Landover, Maryland (a suburb of Washington, D.C.). In 1997 the team moved to the arena now called Capital One Arena,
their present home arena in Washington, D.C.
</item 19>

<item 20>
Buffalo Braves
The Buffalo Braves were an American professional basketball franchise based in Buffalo, New York. The Braves competed in the National Basketball Association
(NBA) as a member club of the league's Eastern Conference Atlantic Division from 1970 until 1978. In 1978, Braves owner John Y. Brown Jr. swapped franchises
with then - Boston Celtics owner Irv Levin, who then moved the team to San Diego, where it was renamed the San Diego Clippers. The franchise moved to Los
Angeles in 1984, and is now known as the Los Angeles Clippers.
</item 20>

<item 21>
California Golden Seals
The California Golden Seals were a team in the National Hockey League (NHL) from 1967 to 1976. Initially named California Seals, the team was renamed Oakland
Seals partway through the 1967 -- 68 season (on December 8, 1967), and then to California Golden Seals in 1970. The Seals were one of six teams added to the
league as part of the 1967 NHL expansion. Based in Oakland, California, they played their home games at the Oakland -- Alameda County Coliseum Arena. However,
the Seals were never successful at the gate, and eventually moved to Cleveland to become the Cleveland Barons in 1976.
</item 21>

<item 22>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 22>

<item 23>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 23>

<item 24>
Milwaukee Badgers
The Milwaukee Badgers were a professional American football team, based in Milwaukee, Wisconsin, that played in the National Football League from 1922 to 1926.
The team played its home games at Athletic Park, later known as Borchert Field, on Milwaukee's north side. The team was notable for having a large number of
African-American players for the time.
</item 24>

<item 25>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 25>

<item 26>
Richmond Arena
It served as the site of basketball games for the Spiders from 1954 through 1971, and was a "regional" home of the Virginia Squires of the American Basketball
Association during their first year in the Commonwealth. It also served as the site of the Southern Conference men's basketball championship tournament from
1955 through 1963. In addition to basketball, the 5,152-seat arena also played host to numerous exhibitions, concerts and professional wrestling and boxing
events. The largest crowd to ever see an event in the building was 6,022 for a Harlem Globetrotters game in 1955.
</item 26>

<item 27>
Southern California
Professional sports teams in Southern California include teams from the NFL (Los Angeles Rams, San Diego Chargers); NBA (Los Angeles Lakers, Los Angeles
Clippers); MLB (Los Angeles Dodgers, Los Angeles Angels of Anaheim, San Diego Padres); NHL (Los Angeles Kings, Anaheim Ducks); and MLS (LA Galaxy).
</item 27>

<item 28>
Exhibition game
The Arena Football League briefly had a two-game exhibition season in the early 2000s, a practice that ended in 2003 with a new television contract. Exhibition
games outside of a structured season are relatively common among indoor American football leagues; because teams switch leagues frequently at that level of
play, it is not uncommon to see some of the smaller leagues schedule exhibition games against teams that are from another league, about to join the league as a
probational franchise, or a semi-pro outdoor team to fill holes in a schedule.
</item 28>

<item 29>
Los Angeles Memorial Coliseum
The Los Angeles Memorial Coliseum is an American outdoor sports stadium located in the Exposition Park neighborhood of Los Angeles, California, United States.
The stadium serves as the home to the University of Southern California (USC) Trojans football team, and as the temporary home of the Los Angeles Rams of the
National Football League (NFL). The Coliseum was home to the Rams from 1946 to 1979, when they moved to Anaheim Stadium in Anaheim, California, and is serving
as their home stadium again until the completion of Los Angeles Stadium at Hollywood Park in Inglewood, California. The facility has a permanent seating
capacity of 93,607 for USC football and Rams games, making it the largest football stadium in the Pac - 12 Conference and the NFL.
</item 29>

<item 30>
Arena Football League
Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden
in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at
the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by
a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
</item 30>

<item 31>
Al Michaels (American football)
After attending Ohio State University, he joined the Akron Pros of the National Football League, and played a total of 14 games for the team in the 1923 and
1924 seasons, earning first-team All-Pro honors in 1923. In 1925, he played for the Cleveland Bulldogs, appearing in all 14 of the team's contests. The
following year, Michaels joined the Cleveland Panthers of the new American Football League and appeared in all five games the team played before folding.
</item 31>

<item 32>
BC Lions
The BC Lions are a professional Canadian football team competing in the West Division of the Canadian Football League (CFL). Based in Vancouver, British
Columbia, the Lions play their home games at BC Place.
</item 32>

<item 33>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
</item 33>

<item 34>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 34>

<item 35>
Huntsville Rockets
The Huntsville Rockets were a professional American football team based in Huntsville, Alabama, from 1962 through 1966. They played their home games at
Goldsmith–Schiffman Field.
</item 35>

<item 36>
Green Bay Packers
The Green Bay Packers is a professional American football team based in Green Bay, Wisconsin. The Packers compete in the National Football League (NFL) as a
member club of the league's National Football Conference (NFC) North division. It is the third - oldest franchise in the NFL, dating back to 1919, and is the
only non-profit, community - owned major league professional sports team based in the United States. Home games have been played at Lambeau Field since 1957.
</item 36>

<item 37>
Exhibition game
However, from 1971 to 1975, NBA teams played preseason exhibitions against American Basketball Association teams. In the early days of the NBA, league clubs
sometimes challenged the legendary barnstorming Harlem Globetrotters, with mixed success. The NBA has played preseason games in Europe and Asia. In the 2006 and
2007 seasons, the NBA and the primary European club competition, the Euroleague, conducted a preseason tournament featuring two NBA teams and the finalists from
that year's Euroleague.[citation needed] In the 1998-99 and 2011-12 seasons, teams were limited to only two preseason games due to lockouts.
</item 37>

<item 38>
Los Angeles Lakers
The Los Angeles Lakers are an American professional basketball team based in Los Angeles. The Lakers compete in the National Basketball Association (NBA), as a
member of the league's Western Conference in the Pacific Division. The Lakers play their home games at Staples Center, an arena shared with the NBA's Los
Angeles Clippers, the Los Angeles Sparks of the Women's National Basketball Association, and the Los Angeles Kings of the National Hockey League. The Lakers are
one of the most successful teams in the history of the NBA, and have won 16 NBA championships, the second-most behind the Boston Celtics.
</item 38>

<item 39>
New Haven, Connecticut
New Haven has a history of professional sports franchises dating back to the 19th century and has been the home to professional baseball, basketball, football,
hockey, and soccer teams—including the New York Giants of the National Football League from 1973 to 1974, who played at the Yale Bowl. Throughout the second
half of the 20th century, New Haven consistently had minor league hockey and baseball teams, which played at the New Haven Arena (built in 1926, demolished in
1972), New Haven Coliseum (1972–2002), and Yale Field (1928–present).
</item 39>

<item 40>
Original Six
Part of a series on the History of the NHL National Hockey League Founding (1917 -- 1942) Original Six (1942 -- 1967) Expansion era (1967 -- 1992) Modern era
(1992 -- present) Ice hockey portal
</item 40>

<item 41>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 41>

<item 42>
Winston Foster
Born in South Yardley, Birmingham, Foster joined Birmingham City as a junior, making his first team debut at the age of 19 as a full back. For the next three
seasons he played occasionally for the first team either at full back or as Trevor Smith's deputy at centre-half, most notably in the first leg of the 1961
Inter-Cities Fairs Cup Final against A.S. Roma. When Smith sustained the injury that resulted in him leaving the club, Foster took over at centre half and kept
his place for another couple of seasons. He was used less frequently in his last two years at the club, and spent three months on loan at Crewe Alexandra before
making a permanent move to Plymouth Argyle where he ended his Football League career. He went on to play for Chelmsford City and Bromsgrove Rovers, and spent
one season as Bromsgrove's assistant manager.
</item 42>

<item 43>
2017 Arena Football League season
The 2017 Arena Football League season is the 30th season in the history of the Arena Football League (AFL). Prior to the start of the season, the league
contracted to five teams. The 14 - game regular season began on April 7, 2017, when the two new teams, the Baltimore Brigade and the Washington Valor, faced off
in the Verizon Center, and ended on August 5, 2017, when the Tampa Bay Storm lost against the Philadelphia Soul.
</item 43>

<item 44>
Super Bowl XXXVII
Super Bowl XXXVII was an American football game between the American Football Conference (AFC) champion Oakland Raiders and the National Football Conference
(NFC) champion Tampa Bay Buccaneers to decide the National Football League (NFL) champion for the 2002 season. The Buccaneers defeated the Raiders by the score
of 48 -- 21, tied with Super Bowl XXXV for the seventh largest Super Bowl margin of victory, and winning their first ever Super Bowl. The game, played on
January 26, 2003 at Qualcomm Stadium in San Diego, California, was the sixth Super Bowl to be held a week after the conference championship games (XVII, XXV,
XXVIII, XXXIV, and XXXVI). It was also the last Super Bowl played in the month of January. Super Bowl XXXVI was the first to be played in February, due to the
NFL postponing games for a week after the September 11 attacks. Starting with Super Bowl XXXVIII in 2004, the Super Bowl has been permanently played in
February. This was the last Super Bowl until Super Bowl 50 to take place in California.
</item 44>

<item 45>
California Golden Seals
The California Golden Seals were a professional ice hockey club that competed in the National Hockey League (NHL) from 1967 to 1976. Initially named the
California Seals, the team was renamed the Oakland Seals partway through the 1967–68 season (on December 8, 1967) and then to the California Golden Seals in
1970, after two games as the Bay Area Seals. The Seals were one of six teams added to the league as part of the 1967 NHL expansion. Based in Oakland,
California, they played their home games at the Oakland–Alameda County Coliseum Arena. The Seals were never successful at the gate, qualifying for the
postseason in only two of their nine seasons and failing to obtain a winning record in each, and eventually moved to Cleveland to become the Cleveland Barons in
1976. They are the only franchise from the 1967 expansion to not reach the Stanley Cup Finals.
</item 45>

<item 46>
Touchback
In standard outdoor American football, the team awarded the touchback receives possession of the ball at its own 25 - yard line in college football, and the 25
yard - line for professional football, on kickoffs and free kicks after a safety as of the 2012 season. In arena football, and other indoor football games, a
touchback results in the team awarded the touchback receiving the football at its own 3 - yard line. This can result from any of the above events except for
punting, which is not a part of arena football. (In arena football, a kicked ball usually bounces back into play off of the rebound nets, but the above can
still occur when the ball lands in the slack nets behind the goalposts after a kickoff, passes under the rebound nets and out of play, or in the event of
fumbles and interceptions.)
</item 46>

<item 47>
Lambeau Field
Lambeau Field is an outdoor athletic stadium in the north central United States, located in Green Bay, Wisconsin. The home field of the Green Bay Packers of the
National Football League (NFL), it opened in 1957 as City Stadium, replacing the original City Stadium at East High School as the Packers' home field.
Informally known as New City Stadium for its first eight seasons, it was renamed in August 1965 in memory of Packers founder, player, and long-time head coach,
Curly Lambeau, who had died two months earlier.
</item 47>

<item 48>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 48>

<item 49>
History of the San Diego Chargers
The professional American football team the Los Angeles Chargers was founded in 1959 as a charter member of the American Football League. The team played the
1960 season in Los Angeles and moved to San Diego the following year, where they played from 1961 - 2016. The Chargers' returned to Los Angeles in 2017.
</item 49>

<item 50>
History of the Los Angeles Rams
The Los Angeles Rams are a professional American football team that play in the National Football League (NFL). The Rams franchise was founded in 1936 as the
Cleveland Rams in the short - lived second American Football League before joining the NFL the next year. In 1946, the franchise moved to Los Angeles. The Rams
franchise remained in the metro area until 1994, when they moved to St. Louis, and were known as the St. Louis Rams from 1995 to 2015. The Rams franchise
returned to Los Angeles in 2016. This article chronicles the franchise's history during their time in Los Angeles, from playing at the Los Angeles Memorial
Coliseum between 1946 and 1979, to playing at Anaheim Stadium (now known as Angel Stadium of Anaheim) in Anaheim from 1980 to 1994, and its return to Southern
California beginning with the 2016 season.
</item 50>
=== END ITEM id=2f99b8b335765b45 ===

=== ITEM id=0fa7cbedf8a2aac1 ===
Gold sentences and facts:
Sentence 0: Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
  Fact 0.0: Blair was born in Holley, New York.
  Fact 0.1: In 1839, Blair's family moved to LaSalle County, Illinois.
  Fact 0.2: In 1851, Blair encountered missionaries from the Latter Day Saint movement.
  Fact 0.3: On October 8, 1851, Blair was baptized by William Smith.
  Fact 0.4: William Smith was the younger brother of Joseph Smith.
  Fact 0.5: Joseph Smith was the founder of the Latter Day Saint movement.
Sentence 1: Holley is a village in the town of Murray in Orleans County, New York, United States. The population was 1,811 at the 2010 census. It is part of the Rochester Metropolitan Statistical Area.
  Fact 1.0: Holley is a village in the town of Murray in Orleans County, New York, United States.
  Fact 1.1: Holley's population was 1,811 at the 2010 census.
  Fact 1.2: Holley is part of the Rochester Metropolitan Statistical Area.

Retrieved items:
<item 1>
William Wilkinson (footballer)
William H. Wilkinson was a footballer who made 29 appearances in the Football League playing for Rotherham Town and Lincoln City in the 1890s. A goalkeeper, he
also played non-league football for South Shore, Chatham and Gravesend United.
</item 1>

<item 2>
Billy Williams
Billy Williams Williams in 2013 Left fielder Born: (1938 - 06 - 15) June 15, 1938 (age 80) Whistler, Alabama Batted: Left Threw: Right MLB debut August 6, 1959,
for the Chicago Cubs Last MLB appearance October 2, 1976, for the Oakland Athletics MLB statistics Batting average. 290 Hits 2,711 Home runs 426 Runs batted in
1,475 Teams Chicago Cubs (1959 -- 1974) Oakland Athletics (1975 -- 1976) Career highlights and awards 6 × All - Star (19622, 1964, 1965, 1968, 1972, 1973) NL
Rookie of the Year (1961) NL batting champion (1972) Chicago Cubs # 26 retired Member of the National Baseball Hall of Fame Induction Vote 85.71% (sixth ballot)
</item 2>

<item 3>
William H. Boyce
William Henry Boyce, (November 28, 1855 – February 6, 1942) was an American lawyer and politician from Georgetown, in Sussex County, Delaware, and later from
Dover, in Kent County, Delaware. He was a member of the Democratic Party, who served as Associate Justice of the Delaware Superior Court and U. S.
Representative from Delaware.
</item 3>

<item 4>
Douglas Fairbairn
Born Douglas Behl in Elmira, New York, to Jean Melissa "Missy" (née Fairbairn) and Martin E. Behl. His father was born in Westphalen, Germany, and came to
America as a toddler. His mother was born in Huntsville, Ontario, Canada. His parents moved around a lot, married in Cleveland, Ohio in 1918, they lived in
Pennsylvania, New York, and New Jersey. His parents got a divorce when he was a child and he never saw his father again. (His father moved back to New York City
and later died in Santa Barbara, California in 1967.) His mother later remarried, to Wesley Hibbard Bunce, and they moved to Coconut Grove, Florida in 1938.
After going by Douglas Bunce for a time, although not officially, he legally changed his last name to his mother's maiden name in 1955.
</item 4>

<item 5>
William W. Blair
Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint
movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
</item 5>

<item 6>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 6>

<item 7>
William B. Broydrick
William B. Broydrick (born October 30, 1948 in Boston, Massachusetts), was a member of the Wisconsin State Assembly, serving in the 16th Assembly District. He
graduated from Cornell University with a B.A. in Government in 1970 and attended Johns Hopkins University 1970-1971. Broydrick is married with one child.
</item 7>

<item 8>
John Blair Smith Todd
John Blair Smith Todd (April 4, 1814 – January 5, 1872) was a Delegate from Dakota Territory to the United States House of Representatives and a general in the
Union Army during the American Civil War.
</item 8>

<item 9>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 9>

<item 10>
Blair Athol, New South Wales
Blair Athol is a suburb of Sydney, in the state of New South Wales, Australia. Blair Athol is located 57 kilometres south-west of the Sydney central business
district, in the local government area of the City of Campbelltown and is part of the Macarthur region.
</item 10>
=== END ITEM id=0fa7cbedf8a2aac1 ===
