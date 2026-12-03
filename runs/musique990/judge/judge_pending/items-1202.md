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

=== ITEM id=3cbd971583e5f439 ===
Gold sentences and facts:
Sentence 0: Year Player Sacks Team 1982 Doug Martin * 11.5 Minnesota Vikings Mark Gastineau * 19.0 New York Jets 1984 Mark Gastineau * 22.0 New York Jets 1985 Richard Dent 17.0 Chicago Bears 1986 Lawrence Taylor 20.5 New York Giants Reggie White 21.0 Philadelphia Eagles Reggie White 18.0 Philadelphia Eagles Chris Doleman 21.0 Minnesota Vikings Derrick Thomas 20.0 Kansas City Chiefs 1991 Pat Swilling 17.0 New Orleans Saints Clyde Simmons 19.0 Philadelphia Eagles Neil Smith 15.0 Kansas City Chiefs Kevin Greene 14.0 Pittsburgh Steelers 1995 Bryce Paup 17.5 Buffalo Bills Kevin Greene 14.5 Carolina Panthers John Randle 15.5 Minnesota Vikings 1998 Michael Sinclair 16.5 Seattle Seahawks 1999 Kevin Carter 17.0 St. Louis Rams 2000 La'Roi Glover 17.0 New Orleans Saints Michael Strahan 22.5 New York Giants 2002 Jason Taylor 18.5 Miami Dolphins 2003 Michael Strahan 18.5 New York Giants Dwight Freeney 16.0 Indianapolis Colts 2005 Derrick Burgess 16.0 Oakland Raiders 2006 Shawne Merriman 17.0 San Diego Chargers 2007 Jared Allen 15.5 Kansas City Chiefs 2008 DeMarcus Ware 20.0 Dallas Cowboys 2009 Elvis Dumervil 17.0 Denver Broncos DeMarcus Ware 15.5 Dallas Cowboys 2011 Jared Allen 22.0 Minnesota Vikings 2012 J.J. Watt 20.5 Houston Texans 2013 Robert Mathis 19.5 Indianapolis Colts 2014 Justin Houston 22.0 Kansas City Chiefs 2015 J.J. Watt 17.5 Houston Texans 2016 Vic Beasley 15.5 Atlanta Falcons 2017 Chandler Jones 17.0 Arizona Cardinals
  Fact 0.0: The list gives the year, player, sacks and team for each NFL sack leader.
  Fact 0.1: In 1982, Doug Martin (marked with *) recorded 11.5 sacks for the Minnesota Vikings.
  Fact 0.2: In 1982, Mark Gastineau (marked with *) recorded 19.0 sacks for the New York Jets.
  Fact 0.3: In 1984, Mark Gastineau (marked with *) recorded 22.0 sacks for the New York Jets.
  Fact 0.4: In 1985, Richard Dent recorded 17.0 sacks for the Chicago Bears.
  Fact 0.5: In 1986, Lawrence Taylor recorded 20.5 sacks for the New York Giants.
  Fact 0.6: In 1986, Reggie White recorded 21.0 sacks for the Philadelphia Eagles.
  Fact 0.7: In 1986, Reggie White recorded 18.0 sacks for the Philadelphia Eagles.
  Fact 0.8: In 1986, Chris Doleman recorded 21.0 sacks for the Minnesota Vikings.
  Fact 0.9: In 1986, Derrick Thomas recorded 20.0 sacks for the Kansas City Chiefs.
  Fact 0.10: In 1991, Pat Swilling recorded 17.0 sacks for the New Orleans Saints.
  Fact 0.11: In 1991, Clyde Simmons recorded 19.0 sacks for the Philadelphia Eagles.
  Fact 0.12: In 1991, Neil Smith recorded 15.0 sacks for the Kansas City Chiefs.
  Fact 0.13: In 1991, Kevin Greene recorded 14.0 sacks for the Pittsburgh Steelers.
  Fact 0.14: In 1995, Bryce Paup recorded 17.5 sacks for the Buffalo Bills.
  Fact 0.15: In 1995, Kevin Greene recorded 14.5 sacks for the Carolina Panthers.
  Fact 0.16: In 1995, John Randle recorded 15.5 sacks for the Minnesota Vikings.
  Fact 0.17: In 1998, Michael Sinclair recorded 16.5 sacks for the Seattle Seahawks.
  Fact 0.18: In 1999, Kevin Carter recorded 17.0 sacks for the St. Louis Rams.
  Fact 0.19: In 2000, La'Roi Glover recorded 17.0 sacks for the New Orleans Saints.
  Fact 0.20: In 2000, Michael Strahan recorded 22.5 sacks for the New York Giants.
  Fact 0.21: In 2002, Jason Taylor recorded 18.5 sacks for the Miami Dolphins.
  Fact 0.22: In 2003, Michael Strahan recorded 18.5 sacks for the New York Giants.
  Fact 0.23: In 2003, Dwight Freeney recorded 16.0 sacks for the Indianapolis Colts.
  Fact 0.24: In 2005, Derrick Burgess recorded 16.0 sacks for the Oakland Raiders.
  Fact 0.25: In 2006, Shawne Merriman recorded 17.0 sacks for the San Diego Chargers.
  Fact 0.26: In 2007, Jared Allen recorded 15.5 sacks for the Kansas City Chiefs.
  Fact 0.27: In 2008, DeMarcus Ware recorded 20.0 sacks for the Dallas Cowboys.
  Fact 0.28: In 2009, Elvis Dumervil recorded 17.0 sacks for the Denver Broncos.
  Fact 0.29: In 2009, DeMarcus Ware recorded 15.5 sacks for the Dallas Cowboys.
  Fact 0.30: In 2011, Jared Allen recorded 22.0 sacks for the Minnesota Vikings.
  Fact 0.31: In 2012, J.J. Watt recorded 20.5 sacks for the Houston Texans.
  Fact 0.32: In 2013, Robert Mathis recorded 19.5 sacks for the Indianapolis Colts.
  Fact 0.33: In 2014, Justin Houston recorded 22.0 sacks for the Kansas City Chiefs.
  Fact 0.34: In 2015, J.J. Watt recorded 17.5 sacks for the Houston Texans.
  Fact 0.35: In 2016, Vic Beasley recorded 15.5 sacks for the Atlanta Falcons.
  Fact 0.36: In 2017, Chandler Jones recorded 17.0 sacks for the Arizona Cardinals.
Sentence 1: Chandler James Jones (born February 27, 1990) is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL). Jones was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft. He played college football at Syracuse. He is the younger brother of current UFC Light Heavyweight Champion Jon Jones and of former National Football League (NFL) player Arthur Jones.
  Fact 1.0: Chandler James Jones was born on February 27, 1990.
  Fact 1.1: Chandler James Jones is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL).
  Fact 1.2: Jones was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft.
  Fact 1.3: Jones played college football at Syracuse.
  Fact 1.4: Jones is the younger brother of current UFC Light Heavyweight Champion Jon Jones.
  Fact 1.5: Jones is the younger brother of former NFL player Arthur Jones.

Retrieved items:
<item 1>
Ichiro Suzuki
Between his major league career in both Japan and the United States, Ichiro has the most hits by any player in top - tier professional leagues. He also has
recorded the most hits of all Japanese born players in MLB history.
</item 1>

<item 2>
Sinead Farrelly
Sinead Louise Farrelly (born November 16, 1989) is a retired American professional soccer midfielder. She previously played for Boston Breakers of the National
Women's Soccer League. In 2011, she played for the Philadelphia Independence of the WPS and was a member of the United States U-23 women's national soccer team.
She was selected by the Philadelphia Independence as the No. 2 overall pick in the 2011 WPS Draft from University of Virginia. She was a Hermann Trophy
semifinalist in 2009.
</item 2>

<item 3>
Adam Timmerman
He played for the Green Bay Packers and St. Louis Rams between 1995 and 2006. A Second-team All-Pro selection in 2001, Timmerman went to four Super Bowls in his
career, winning Super Bowl XXXI with the Packers and Super Bowl XXXIV with the Rams.
</item 3>

<item 4>
Al Michaels (American football)
After attending Ohio State University, he joined the Akron Pros of the National Football League, and played a total of 14 games for the team in the 1923 and
1924 seasons, earning first-team All-Pro honors in 1923. In 1925, he played for the Cleveland Bulldogs, appearing in all 14 of the team's contests. The
following year, Michaels joined the Cleveland Panthers of the new American Football League and appeared in all five games the team played before folding.
</item 4>

<item 5>
Forbes' list of the most valuable sports teams
The world's most valuable sports teams, as ranked annually by the American magazine Forbes, include teams from association football, American football,
baseball, and basketball. National Football League franchise Dallas Cowboys, valued at $4.2 billion, was named the world's most valuable sports team of 2017,
becoming the first non-association football team to top Forbes' ranking since its inception in 2010. English club Manchester United (2010 -- 12) and Spanish
club Real Madrid (2013 -- 15) have previously each been named the most valuable team three times.
</item 5>

<item 6>
Willie Mays
Mays won two National League (NL) Most Valuable Player (MVP) awards, ended his career with 660 home runs - third at the time of his retirement and currently
fifth all - time - and won a record - tying 12 Gold Glove awards beginning in 1957, when the award was introduced.
</item 6>

<item 7>
Kobe Bryant
With career averages of 25.0 points, 5.2 rebounds, 4.7 assists, and 1.4 steals per game, he is considered one of the most complete players in NBA history. He
was the first player in NBA history to have at least 30,000 career points and 6,000 career assists, and is one of only four players with 25,000 points, 6,000
rebounds and 6,000 assists. Bryant led the NBA in scoring during the 2005 -- 06 and 2006 -- 07 seasons. His 81 - point performance against Toronto in 2006 was
the second - highest in NBA history, behind only Chamberlain's 100. He has scored at least 50 points 24 times in his career, which is third in league history
behind Jordan (31) and Chamberlain (118); six times Bryant scored at least 60. He was just the third player in NBA history to average 40 points in a calendar
month, which he has accomplished four times.
</item 7>

<item 8>
Patrick Mahomes
Patrick Lavon Mahomes II (born September 17, 1995) is an American football quarterback for the Kansas City Chiefs of the National Football League (NFL). He
played college football at Texas Tech, and was drafted by the Chiefs with the tenth overall pick in the 2017 NFL Draft. Mahomes is the son of former MLB pitcher
Pat Mahomes.
</item 8>

<item 9>
Jeremy Staat
Jeremy Ray Staat (born October 10, 1976) is a former American football defensive end who played for the Pittsburgh Steelers from 1998 and the St. Louis Rams for
two games in 2003. He also played for the Los Angeles Avengers arena football team. He is a United States Marine, and has served in Iraq.
</item 9>

<item 10>
Green Bay Packers
The Green Bay Packers is a professional American football team based in Green Bay, Wisconsin. The Packers compete in the National Football League (NFL) as a
member club of the league's National Football Conference (NFC) North division. It is the third - oldest franchise in the NFL, dating back to 1919, and is the
only non-profit, community - owned major league professional sports team based in the United States. Home games have been played at Lambeau Field since 1957.
</item 10>

<item 11>
Moses Malone
Malone led the NBA in rebounding six times, including a then - record five straight seasons (1981 -- 1985). He finished his career as the all - time leader in
offensive rebounds after leading both the ABA and NBA in the category a combined nine times. Malone was nicknamed ``Chairman of the Boards ''for his rebounding
prowess. Combining his ABA and NBA statistics, he ranks seventh all - time in career points (29,580) and third in total rebounds (17,834). He was named to both
the ABA All - Time Team and the NBA's 50th Anniversary All - Time Team.
</item 11>

<item 12>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Cleveland Cavaliers Position Small forward League NBA (1984 - 12 - 30) December 30, 1984 (age 33) Akron,
Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron, Ohio)
NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland Cavaliers
2010 -- 2014 Miami Heat 2014 -- present Cleveland Cavaliers Career highlights and awards 3 × NBA champion (2012, 2013, 2016) 3 × NBA Finals MVP (2012, 2013,
2016) 4 × NBA Most Valuable Player (2009, 2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008,
</item 12>

<item 13>
Chuck Ramsey
Lowell Wallace "Chuck" Ramsey (born February 24, 1952 in Rock Hill, South Carolina), is a former American football player, who was a punter with the New York
Jets for eight seasons. Previously he played with the Chicago Fire of the World Football League.
</item 13>

<item 14>
Kobe Bryant
Bryant was voted the league MVP in 2008 and led his team to the 2008 NBA Finals as the first seed in the Western Conference. In the 2008 Summer Olympics, he won
a gold medal as a member of the U.S. men's basketball team, occasionally referred to as ``The Redeem Team ''. He won another gold medal at the 2012 Summer
Olympics. He led the Lakers to two more championships in 2009 and 2010, winning the Finals MVP award on both occasions.
</item 14>

<item 15>
Monday Night Football
The franchise with the most Monday night appearances is the Miami Dolphins. The San Francisco 49ers won their record 48th Monday Night game with a 28 -- 0 win
over the Los Angeles Rams on September 12, 2016.
</item 15>

<item 16>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (626), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 16>

<item 17>
Doug Williams (quarterback)
Douglas Lee Williams (born August 9, 1955) is a former American football quarterback and former head coach of the Grambling State Tigers football team. Williams
is known for his remarkable performance in Super Bowl XXII. Williams, who was named the Super Bowl MVP, passed for a Super Bowl record 340 yards and four
touchdowns, with one interception. He was the first African - American starting quarterback to win a Super Bowl. Williams also became the first player in Super
Bowl history to pass for four touchdowns in a single quarter, and four in a half. Williams is now a team executive for the Redskins, being hired for that role
in 2014.
</item 17>

<item 18>
Penn State Nittany Lions football
Established in 1887, the Nittany Lions have achieved numerous on - field successes, the most notable of which include two consensus national championships (1982
and 1986), four Big Ten Conference Championships (in 1994, 2005, 2008, and 2016), and 48 appearances in college bowl games, with a postseason bowl record of 29
-- 17 -- 2. The team is also # 8 all - time in total - wins, one game behind Oklahoma and Alabama. The Nittany Lions play their home games at Beaver Stadium,
located on - campus in University Park, Pennsylvania. With an official seating capacity of 106,572, Beaver Stadium is the second - largest stadium in the
western hemisphere, behind only Michigan Stadium in Ann Arbor, Michigan. The team is currently coached by James Franklin.
</item 18>

<item 19>
Bill Goldberg
Goldberg earned a scholarship to play for the University of Georgia Bulldogs football team where he served as a defensive tackle. He was taken by the Los
Angeles Rams in the 11th round, with the 302nd overall selection, in the 1990 NFL draft.
</item 19>

<item 20>
Super Bowl XXXII
Super Bowl XXXII was an American football game played between the National Football Conference (NFC) champion Green Bay Packers (who were defending their Super
Bowl XXXI championship) and the American Football Conference (AFC) champion Denver Broncos to decide the National Football League (NFL) champion for the 1997
season. The Broncos defeated the Packers by the score of 31–24. The game was played on January 25, 1998 at Qualcomm Stadium in San Diego, California, the second
time that the Super Bowl was held in that city. Super Bowl XXXII also made Qualcomm Stadium the only stadium in history to have the Super Bowl and the World
Series in the same year.
</item 20>

<item 21>
Darrent Williams
Darrent Demarcus Williams (September 27, 1982 – January 1, 2007) was an American football player for the Denver Broncos of the National Football League. After
attending high school in Fort Worth, Texas, Williams played football at Oklahoma State University. He was a second-round draft pick by the Broncos in 2005.
Williams was killed in a drive-by shooting the day after he finished his second season with the Broncos.
</item 21>

<item 22>
Johnson Bademosi
Johnson Bademosi (born July 23, 1990) is an American football cornerback and special teamer for the Houston Texans of the National Football League (NFL). He was
signed by the Cleveland Browns as an undrafted free agent in 2012. He was a member of the football, rugby, and track and field teams at Gonzaga College High
School and went on to play college football for Stanford University.
</item 22>

<item 23>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. LeBron James holds the record for most All - Star Game selections among active players, with 14 selections. LeBron James also holds the
record for most consecutive games played, with 14. Bob Cousy and John Havlicek are tied for second most consecutive games actually played, appearing in 13
straight All - Star Games. Tim Duncan also played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named
to All - Star Game rosters, but never actually played in the game due to injury.
</item 23>

<item 24>
Steve Bell (soccer)
Steve Bell (born January 7, 1975) is a retired American soccer midfielder who played professionally in the Continental Indoor Soccer League and USL A-League. He
is a play-by-play soccer broadcaster and sideline reporter for the Fox Soccer Channel.
</item 24>

<item 25>
Ben Roethlisberger
Roethlisberger earned the AP NFL Offensive Rookie of the Year Award in 2004 and his first Pro Bowl selection in 2007. He became the youngest Super Bowl -
winning quarterback in NFL history, leading the Steelers, in only his second professional season, to a 21 -- 10 victory over the Seattle Seahawks in Super Bowl
XL at the age of 23. Roethlisberger led the Steelers to a second Super Bowl title in four seasons as they defeated the Arizona Cardinals in Super Bowl XLIII, 27
-- 23, after completing a game - winning touchdown pass to Santonio Holmes with 35 seconds left in the game. He appeared in his third Super Bowl in Super Bowl
XLV, but the team would fall by a score of 31 - 25 to the Green Bay Packers.
</item 25>

<item 26>
Lee Smith (baseball)
A native of Jamestown in Bienville Parish in north Louisiana, Smith was scouted by Buck O'Neil and drafted by the Cubs in the 1975 MLB Draft. Smith was an
intimidating figure on the pitcher's mound at 6 feet, 6 inches (1.98 m) and 265 pounds (120 kg) with a 95-mile per hour (150 km/h) fastball. In , Smith set a
National League (NL) record with 47 saves for the St. Louis Cardinals, and was runner-up for the league's Cy Young Award; it was the second of three times he
led the NL in saves, and he later led the American League (AL) once while with the Baltimore Orioles in . He also set the major league career record for games
finished (802), and his 1,022 career games pitched were the third-most in history when he retired; he still holds the team records for career saves for the Cubs
(180), and he also held the Cardinals record (160) until 2006.
</item 26>

<item 27>
List of La Liga top scorers
La Liga's all - time top goalscorer is Lionel Messi, who also holds the record for most goals scored in a season with 50 goals in 2011 - 12. Athletic Bilbao's
Telmo Zarra, who was the competition's all - time top scorer until 2014, was top scorer in six seasons between 1945 and 1953. Four other players -- Lionel
Messi, Real Madrid's Alfredo Di Stéfano, Quini of Sporting de Gijón and Barcelona, and Hugo Sánchez of Atlético Madrid and Real Madrid -- each finished as top
scorer in five seasons.
</item 27>

<item 28>
Scott Lamphear
Scott Lamphear is a retired American soccer defender and coach. He was a 1995 first team All American and the team MVP on the 1995
</item 28>

<item 29>
List of NBA All-Stars
Hall of Famer Kareem Abdul - Jabbar holds the record for most All - Star Game selections and most All - Star Games played. He was selected 19 times and played
in 18 All - Star games. Dirk Nowitzki and LeBron James both hold the record for most All - Star Game selections among active players, with 13 selections. Bob
Cousy, John Havlicek, and LeBron James are tied for the most consecutive games actually played, appearing in 13 straight All - Star Games. Tim Duncan also
played in 13 straight All - Star Games if the lockout - cancelled 1999 game is excluded. Several players were named to All - Star Game rosters, but never
actually played in the game due to injury.
</item 29>

<item 30>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 30>

<item 31>
List of National Football League annual sacks leaders
Louis Rams 2000 La'Roi Glover 17.0 New Orleans Saints Michael Strahan 22.5 New York Giants 2002 Jason Taylor 18.5 Miami Dolphins 2003 Michael Strahan 18.5 New
York Giants Dwight Freeney 16.0 Indianapolis Colts 2005 Derrick Burgess 16.0 Oakland Raiders 2006 Shawne Merriman 17.0 San Diego Chargers 2007 Jared Allen 15.5
Kansas City Chiefs 2008 DeMarcus Ware 20.0 Dallas Cowboys 2009 Elvis Dumervil 17.0 Denver Broncos DeMarcus Ware 15.5 Dallas Cowboys 2011 Jared Allen 22.0
Minnesota Vikings 2012 J.J. Watt 20.5 Houston Texans 2013 Robert Mathis 19.5 Indianapolis Colts 2014 Justin Houston 22.0 Kansas City Chiefs 2015 J.J. Watt 17.5
Houston Texans 2016 Vic Beasley 15.5 Atlanta Falcons 2017 Chandler Jones 17.0 Arizona Cardinals
</item 31>

<item 32>
Lin Chih-chieh
Lin Chih-chieh (; born 11 June 1982 in Hualien County, Taiwan) is a Taiwanese professional basketball player of Amis descent. During his career with the Taiwan
Beer club of the Super Basketball League (SBL), Lin has won one Regular Season most valuable player (MVP) award, two back-to-back Championship Series MVP
awards, and two scoring champion titles. Dubbed "The Beast" (野獸) by local media, Lin is renowned for his ability to boost his team's morale by making
sensational plays and is among the most beloved basketball players in Taiwan.
</item 32>

<item 33>
Tom Brady
Over his career, Brady has won two league MVP awards, five Super Bowls, and four Super Bowl MVP Awards. A 12 - time Pro Bowler, Brady has also twice led the NFL
in passing yardage. As of November 2017, he currently owns the third - highest career passer rating (97.9) among quarterbacks with at least 1,500 career passing
attempts. He has thrown for more passing yards and touchdowns than any quarterback in NFL postseason history; he also has won more playoff games than any other
quarterback. As a result of his highly successful career, Brady is rated among the greatest quarterbacks of all time.
</item 33>

<item 34>
Lonnie Dennis
Lonnie Dennis (born December 10, 1937) is a former professional Canadian football player with the Canadian Football League's the British Columbia Lions. After
playing college football at Brigham Young University, Dennis spent his entire 9-year CFL career as an offensive lineman for the Lions. He was named CFL All-Star
in 1963 and 1964, and was a part of the Lions Grey Cup victory in 1964.
</item 34>

<item 35>
Kevin Durant
35 retired by the University of Texas FIBA World Championship MVP (2010) 2 × USA Basketball Male Athlete of the Year (2010, 2016) McDonald's All - American Game
MVP (2007) Stats at NBA.com Stats at Basketball-Reference.com Medals (hide) Men's basketball Representing United States Olympic Games 2012 London Team 2016 Rio
de Janeiro Team World Championship 2010 Turkey Team
</item 35>

<item 36>
List of Major League Baseball career on-base percentage leaders
Barry Bonds led the National League (NL) in ten seasons, a NL record. Williams also posted the then - highest single - season on - base percentage of. 5528 in
1941, a record that stood for 61 years until Bonds broke it with a. 5817 OBP in 2002. Bonds broke his own record in 2004, setting the current single - season
mark of. 6094.
</item 36>

<item 37>
Erik Jensen (American football)
Erik Jensen (born October 11, 1980 in Appleton, Wisconsin) is a former American football tight end of the National Football League. He was drafted by the St.
Louis Rams in the seventh round of the 2004 NFL Draft. He played college football at Iowa. Jensen was also a member of the San Francisco 49ers, Pittsburgh
Steelers, Dallas Cowboys and Cincinnati Bengals.
</item 37>

<item 38>
Barry Bonds
298 Home runs 762 Hits 2,935 Runs batted in 1,996 Stolen bases 514 Teams Pittsburgh Pirates (1986 -- 1992) San Francisco Giants (1993 -- 2007) Career highlights
and awards 14 × All - Star (1990, 1992 -- 1998, 2000 -- 2004, 2007) 7 × NL MVP (1990, 1992, 1993, 2001 -- 2004) 8 × Gold Glove Award (1990 -- 1994, 1996 --
1998) 12 × Silver Slugger Award (1990 -- 1994, 1996, 1997, 2000 -- 2004) 3 × NL Hank Aaron Award (2001, 2002, 2004) 2 × NL batting champion (2002, 2004) 2 × NL
home run leader (1993, 2001) NL RBI leader (1993) MLB records 762 career home runs 73 home runs in a season 2,558 career walks 688 career intentional walks
</item 38>

<item 39>
Kevin Durant
Virginia) Montrose Christian School (Rockville, Maryland) College Texas (2006 -- 2007) NBA draft 2007 / Round: 1 / Pick: 2nd overall Selected by the Seattle
SuperSonics Playing career 2007 -- present Career history 2007 -- 2016 Seattle SuperSonics / Oklahoma City Thunder 2016 -- present Golden State Warriors Career
highlights and awards NBA champion (2017) NBA Finals MVP (2017) NBA Most Valuable Player (2014) 9 × NBA All - Star (2010 -- 2018) NBA All - Star Game MVP (2012)
5 × All - NBA First Team (2010 -- 2014) 2 × All - NBA Second Team (2016, 2017) 4 × NBA scoring champion (2010 -- 2012, 2014) NBA Rookie of the Year (2008) NBA
Rookie Challenge MVP (2009) 50 -- 40 -- 90 club (2013) Consensus National College Player of the Year (2007) Consensus first - team All - American (2007) Big 12
Player of the Year (2007) No.
</item 39>

<item 40>
Jeff Yorga
Jeff Yorga (born October 31, 1981 in Moose Jaw, Saskatchewan) was a Canadian Football League offensive lineman for the Toronto Argonauts. He was signed as a
free agent by the Argonauts on February 21, 2006. Prior to joining the Argonauts, Yorga played for the University of Regina Rams and the Regina Thunder.
</item 40>

<item 41>
List of Major League Baseball all-time leaders in home runs by pitchers
Wes Ferrell holds the all - time Major League Baseball record for home runs hit while playing the position of pitcher. He hit 37 as a pitcher. Baseball Hall of
Famers Bob Lemon and Warren Spahn are tied for second with 35 career home runs apiece. Red Ruffing, Earl Wilson, and Don Drysdale are the only other pitchers to
hit at least 25 home runs. Jack Stivetts hit a total of 35 home runs in his playing career, 21 as a pitcher.
</item 41>

<item 42>
Max Zaslofsky
Max "Slats" Zaslofsky (December 7, 1925 – October 15, 1985) was an American professional basketball player and coach. He was First Team All-NBA four different
seasons. In 1947–48, at 21 years of age he led the NBA in scoring, and in 1949–50 he led the league in free throw percentage (.843).
</item 42>

<item 43>
David Bascome
David Bascome started his First Division soccer career at the age of 16 with North Village Rams in Bermuda. At 20 years of age, he signed his first professional
contract with the Harrisburg Heat of the National Professional Soccer League, USA. After 13 seasons of professional indoor soccer, Bascome won his first
Championship during his 2003–2004 campaign with the Baltimore Blast.
</item 43>

<item 44>
Premier League records and statistics
Most points in a season: 95, Chelsea (2004 -- 05) Fewest points in a season: 11, Derby County (2007 -- 08) Most points in a season without winning the league:
89, Manchester United (2011 -- 12) Fewest points in a season while winning the league: 75, Manchester United (1996 -- 97) Most points in a season while being
relegated: 42 games: 49, Crystal Palace (1992 -- 93) 38 games: 42, West Ham United (2002 -- 03) Fewest points in a season while surviving relegation: 34, West
Bromwich Albion (2004 -- 05)
</item 44>

<item 45>
Doug Williams (quarterback)
Douglas Lee Williams (born August 9, 1955) is a former American football quarterback and former head coach of the Grambling State Tigers football team. Williams
is known for his remarkable performance with the Washington Redskins in Super Bowl XXII against the Denver Broncos. Williams, who was named the Super Bowl MVP,
passed for a Super Bowl record 340 yards and four touchdowns, with one interception. He was the first African - American starting quarterback to win a Super
Bowl. Williams also became the first player in Super Bowl history to pass for four touchdowns in a single quarter, and four in a half. Williams is now a team
executive for the Redskins, being hired for that role in 2014.
</item 45>

<item 46>
Bob Schmitz
Robert Joseph Schmitz (September 10, 1938 – June 8, 2004) was an American football linebacker who played professionally in the National Football League for the
Pittsburgh Steelers. Schmitz graduated from New Holstein High School in New Holstein, Wisconsin. He then went on to initially attend college at University of
Wisconsin–Madison, then at Montana State University where he earned a Bachelor's degree in Business Administration.
</item 46>

<item 47>
National Football League team captains
Players who have been named a team captain typically have a ``C ''patch on their jerseys. There is a standard design used by all teams participating in the
captaincy program. The patches are in team colors and are worn on the front left or right breast (depending on other patches, etc. worn by the specific team).
The number of stars filled in on the patch represents the number of consecutive years that player has been named captain by that team. If they've been named
captain for longer than four years, the`` C'' on the patch is gold. Some teams (e.g. Pittsburgh and New England) do not have this patch on their jerseys but
still designate captains. In the case of the Green Bay Packers, they would use weekly captains during the regular season, but would switch to assigning captains
whenever they qualify for the playoffs.
</item 47>

<item 48>
Kareem Abdul-Jabbar
Kareem Abdul-Jabbar (born Ferdinand Lewis Alcindor Jr.; April 16, 1947) is an American retired professional basketball player who played 20 seasons in the
National Basketball Association (NBA) for the Milwaukee Bucks and the Los Angeles Lakers. During his career as a center, Abdul-Jabbar was a record six-time NBA
Most Valuable Player (MVP), a record 19-time NBA All-Star, a 15-time All-NBA selection, and an 11-time NBA All-Defensive Team member. A member of six NBA
championship teams as a player and two more as an assistant coach, Abdul-Jabbar twice was voted NBA Finals MVP. In 1996, he was honored as one of the 50
Greatest Players in NBA History. NBA coach Pat Riley and players Isiah Thomas and Julius Erving have called him the greatest basketball player of all time.
</item 48>

<item 49>
Jim Ricca
James Emanuel "Big Jim" Ricca (October 8, 1927 – February 11, 2007) was a professional American football defensive tackle and guard for six seasons in the
National Football League for the Washington Redskins, Philadelphia Eagles and Detroit Lions.
</item 49>

<item 50>
Buster Posey
308 Hits 1,160 Home runs 128 Runs batted in 594 Teams San Francisco Giants (2009 -- present) Career highlights and awards 5 × All - Star (2012, 2013, 2015 --
2017) 3 × World Series champion (2010, 2012, 2014) NL MVP (2012) NL Rookie of the Year (2010) 3 × Silver Slugger Award (2012, 2014, 2015) Gold Glove Award
(2016) NL Hank Aaron Award (2012) NL Comeback Player of the Year (2012) NL batting champion (2012) Golden Spikes Award (2008) Dick Howser Trophy (2008) Medals
(hide) Men's baseball Representing United States World Baseball Classic 2017 Los Angeles Team
</item 50>

<item 51>
NBA Defensive Player of the Year Award
Since its inception, the award has been given to 21 different players. Dikembe Mutombo and Ben Wallace have each won the award a record four times. Dwight
Howard is the only player to ever win the award in three consecutive seasons. Sidney Moncrief, Mark Eaton, Dennis Rodman, Hakeem Olajuwon, Alonzo Mourning, and
Kawhi Leonard have each won it twice. The most recent award recipient is Draymond Green of the Golden State Warriors.
</item 51>

<item 52>
Clay Matthews Jr.
Matthews was drafted by the Browns out of the University of Southern California with the 12th pick in the first round of the 1978 NFL Draft. Clay was a four -
time Pro Bowler for Cleveland and was a cornerstone of the defense for well over a decade. In 1984, Clay recorded 12.0 sacks. He was present at the infamous
Browns playoff losses known as Red Right 88, The Drive, and The Fumble, that kept some very good teams from appearing in a Super Bowl. One of his most memorable
moments as a Brown was in a playoff game against the Bills on January 6, 1990. Jim Kelly and the high flying Bills offense came to Cleveland for a memorable
shootout. With only seconds left in the 4th quarter and clinging to a 34 - 30 lead, Matthews intercepted a Kelly pass on the Brown's two yard line to seal a
Cleveland victory. After the 1993 season, Clay became an Atlanta Falcon. In 1995 at the age of 39, Matthews started all 16 games for the Falcons.
</item 52>

<item 53>
Kevin Durant
Kevin Durant Durant in February 2014 No. 35 -- Golden State Warriors Position Small forward League NBA (1988 - 09 - 29) September 29, 1988 (age 29) Washington,
D.C. Nationality American Listed height 6 ft 9 in (2.06 m) Listed weight 240 lb (109 kg) Career information High school National Christian Academy (Fort
Washington, Maryland) Oak Hill Academy (Mouth of Wilson, Virginia) Montrose Christian School (Rockville,
</item 53>

<item 54>
Cleveland Browns
Since resuming operations in 1999, the Browns have struggled to find success. They have had only two winning seasons (in 2002 and 2007), one playoff appearance
(2002), and no playoff wins. The franchise has also been noted for a lack of stability with quarterbacks, having started 28 players in the position since 1999.
Through the end of the 2017 season, the Browns' win -- loss record since returning to the NFL in 1999 is 88 -- 216. In 2017, the Browns became only the second
team in league history to finish a season with an 0 -- 16 record, joining the 2008 Detroit Lions, and after the Buffalo Bills broke their 17 - year playoff
drought in 2017, the Browns now also hold the longest active playoff drought in the NFL, at 15 seasons.
</item 54>

<item 55>
Will Sherman
Will Sherman (October 20, 1927 – October 11, 1997) was an American football defensive back who played with the National Football League's Los Angeles Rams from
1954 to 1960.
</item 55>

<item 56>
Richard Tardits
Richard Tardits (born July 30, 1965), is a former American football linebacker for the New England Patriots of the National Football League, and a former rugby
player for the United States national rugby union team. He held the record for most sacks in a career at the University of Georgia, until surpassed by David
Pollack in 2004, and he was referred to as 'Le Sack' by fans because of his French birth.
</item 56>

<item 57>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Los Angeles Lakers Position Small forward / Guard League NBA (1984 - 12 - 30) December 30, 1984 (age 33)
Akron, Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron,
Ohio) NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland
Cavaliers 2010 -- 2014 Miami Heat 2014 -- 2018 Cleveland Cavaliers 2018 -- present Los Angeles Lakers Career highlights and awards 3 × NBA champion (2012, 2013,
2016) 3 × NBA Finals MVP (2012, 2013, 2016) 4 × NBA Most Valuable Player (2009, 2010, 2012,
</item 57>

<item 58>
List of National Football League annual sacks leaders
Year Player Sacks Team 1982 Doug Martin * 11.5 Minnesota Vikings Mark Gastineau * 19.0 New York Jets 1984 Mark Gastineau * 22.0 New York Jets 1985 Richard Dent
17.0 Chicago Bears 1986 Lawrence Taylor 20.5 New York Giants Reggie White 21.0 Philadelphia Eagles Reggie White 18.0 Philadelphia Eagles Chris Doleman 21.0
Minnesota Vikings Derrick Thomas 20.0 Kansas City Chiefs 1991 Pat Swilling 17.0 New Orleans Saints Clyde Simmons 19.0 Philadelphia Eagles Neil Smith 15.0 Kansas
City Chiefs Kevin Greene 14.0 Pittsburgh Steelers 1995 Bryce Paup 17.5 Buffalo Bills Kevin Greene 14.5 Carolina Panthers John Randle 15.5 Minnesota Vikings 1998
Michael Sinclair 16.5 Seattle Seahawks 1999 Kevin Carter 17.0 St.
</item 58>

<item 59>
Kobe Bryant
Kobe Bean Bryant (born August 23, 1978) is an American retired professional basketball player and businessman. He played his entire 20 - year career with the
Los Angeles Lakers of the National Basketball Association (NBA). He entered the NBA directly from high school and won five NBA championships with the Lakers.
Bryant is an 18 - time All - Star, 15 - time member of the All - NBA Team, and 12 - time member of the All - Defensive team. He led the NBA in scoring during
two seasons, and ranks third on the league's all - time regular season scoring and fourth on the all - time postseason scoring list. He holds the NBA record for
the most seasons playing with one franchise for an entire career, and is widely regarded as one of the greatest basketball players of all time. Bryant is the
first guard in NBA history to play for at least 20 seasons.
</item 59>

<item 60>
List of National Basketball Association annual scoring leaders
Wilt Chamberlain holds the all - time records for total points scored (4,029) and points per game (50.4) in a season; both records were achieved in the 1961 --
62 season. He also holds the rookie records for points per game when he averaged 37.6 points in the 1959 -- 60 season. Among active players, Kevin Durant has
the highest point total (2,593) and the highest scoring average (32.0) in a season; both were achieved in the 2013 -- 14 season.
</item 60>

<item 61>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 61>

<item 62>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (613), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 62>

<item 63>
Jon Hand
Jon Thomas Hand (born November 13, 1963) is a former professional American football player who was selected by the Indianapolis Colts in the 1st round (4th
overall) of the 1986 NFL Draft. A 6' 6", . defensive end from the University of Alabama, Hand played in nine NFL seasons, all with the Colts. During his playing
days in Indianapolis, he started 110 of 121 career games. Was named to Pro Football Weekly's All-Rookie Team and led the team in sacks three times in 1988,
1989, and 1991. In 1989 Jon was 7th in the AFC in sacks with 10 and in 1988 he led his team with 5 sacks.
</item 63>

<item 64>
Super Bowl curse
The home field curse affects the host team of the Super Bowl. So far no team has yet managed to reach the Super Bowl in their home stadium. Four teams with
Super Bowls in their home venue have qualified for the divisional playoffs: the 1994 Miami Dolphins, the 1998 Miami Dolphins, the 2016 Houston Texans, and the
2017 Minnesota Vikings, the Vikings being the first to qualify for their conference's title game. From 1966 -- 2011 (excluding the six Super Bowl games held in
a stadium without a professional team), the Super Bowl host team has had 11 winning seasons, four split seasons, and 25 losing seasons. Mathematically, the
probability of that many losing seasons or more occurring by chance (assuming a 50 percent chance of having a losing season (disregarding. 500 seasons)) is 7.69
percent. It should be noted, however, that the Super Bowl host stadium is selected several years before the game is played, without regard to the teams that
qualify.
</item 64>

<item 65>
LeBron James
Basketball (2001 -- 2003) Stats at NBA.com Stats at Basketball-Reference.com Medals (hide) Men's basketball Representing the United States Olympic Games 2008
Beijing Team 2012 London Team 2004 Athens Team FIBA World Championship 2006 Japan FIBA Americas Championship 2007 Las Vegas
</item 65>

<item 66>
Super Bowl XLVIII
Super Bowl XLVIII was an American football game between the American Football Conference (AFC) champion Denver Broncos and National Football Conference (NFC)
champion Seattle Seahawks to decide the National Football League (NFL) champion for the 2013 season. The Seahawks defeated the Broncos 43 -- 8, the largest
margin of victory for an underdog and tied for the third largest point differential overall (35) in Super Bowl history with Super Bowl XXVII (1993). It was the
first time the winning team scored over 40 points, while holding their opponent to under 10. This became the first Super Bowl victory for the Seahawks and the
fifth Super Bowl loss for the Broncos, the most of any team. The game was played on February 2, 2014, at MetLife Stadium at the Meadowlands Sports Complex in
East Rutherford, New Jersey, the first Super Bowl played outdoors in a cold - weather city and the first Super Bowl to be played on February 2.
</item 66>

<item 67>
Tony Peña
410 Teams As player Pittsburgh Pirates (1980 -- 1986) St. Louis Cardinals (1987 -- 1989) Boston Red Sox (1990 -- 1993) Cleveland Indians (1994 -- 1996) Chicago
White Sox (1997) Houston Astros (1997) As manager Kansas City Royals (2002 -- 2005) As coach New York Yankees (2006 -- 2017) Career highlights and awards 5 ×
All - Star (1982, 1984 -- 1986, 1989) World Series champion (2009) 4 × Gold Glove Award (1983 -- 1985, 1991) AL Manager of the Year (2003) Member of the
Caribbean Baseball Hall of Fame Induction 2016
</item 67>

<item 68>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 68>

<item 69>
List of Major League Baseball single-game hits leaders
43 different players have recorded at least six hits in an extra-inning Major League Baseball (MLB) game to date. Only Jimmie Foxx has accomplished the feat
more than once in his career and no player has ever amassed more than nine hits in a game, with Johnny Burnett holding that distinction. Kirby Puckett is the
only player to collect six hits in both a nine - inning and an extra-inning game.
</item 69>

<item 70>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 70>

<item 71>
Chandler Jones
Chandler James Jones (born February 27, 1990) is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL). Jones
was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft. He played college football at Syracuse. He is the younger brother of
current UFC Light Heavyweight Champion Jon Jones and of former National Football League (NFL) player Arthur Jones.
</item 71>

<item 72>
Chicago Cubs
In June, 1998 Sammy Sosa exploded into the pursuit of Roger Maris' home run record. Sosa had 13 home runs entering the month, representing less than half of
Mark McGwire's total. Sosa had his first of four multi-home run games that month on June 1, and went on to break Rudy York's record with 20 home runs in the
month, a record that still stands. By the end of his historic month, the outfielder's 33 home runs tied him with Ken Griffey, Jr. and left him only four behind
McGwire's 37. Sosa finished with 66 and won the NL MVP Award.
</item 72>

<item 73>
Bryan Payton
Bryan Payton (born August 2, 1986 in West Covina, California) is a professional Canadian football linebacker most recently for the Toronto Argonauts of the
Canadian Football League. He signed as a free agent with the Argonauts on May 16, 2012. Payton was a member of the 100th Grey Cup winning team. He also played
college football for the Oregon State Beavers.
</item 73>

<item 74>
Seattle Seahawks
The Seahawks have won 10 division titles and three conference championships. They are the only team to have played in both the AFC and NFC Championship Games.
They have appeared in three Super Bowls: losing 21 -- 10 to the Pittsburgh Steelers in Super Bowl XL, defeating the Denver Broncos 43 -- 8 for their first
championship in Super Bowl XLVIII, and losing 28 -- 24 to the New England Patriots in Super Bowl XLIX.
</item 74>

<item 75>
Tom Brady
Brady has been honored with four Super Bowl MVP awards (Super Bowl XXXVI, XXXVIII, XLIX, and LI), the most ever by a single player, has won two league MVP
awards (2007 and 2010), has been selected to 12 Pro Bowls, and has led his team to more division titles (14) than any other quarterback in NFL history. As of
the end of the 2016 season, Brady is fourth all - time in career passing yards, fourth in career touchdown passes, and third in career passer rating. His career
postseason record is 25 -- 9, winning more playoff games than any other quarterback, and he has appeared in more playoff games than any player at any position.
Brady has never had a losing season as a starting quarterback in the NFL. His combined regular - season and postseason wins are also the most of any quarterback
in NFL history. Because of his accomplishments and accolades, many analysts and sportswriters consider Brady to be among the greatest quarterbacks of all time.
Due to his late draft selection, Brady is considered to be the biggest ``steal ''in the history of the NFL Draft.
</item 75>

<item 76>
Yao Ming
Yao was pressured to enter the NBA draft in 1999 by Li Yaomin, the deputy general manager of the Shanghai Sharks. Li also influenced Yao to sign a contract for
Evergreen Sports Inc. to serve as his agent. The agreement entitled Evergreen to 33% of Yao's earnings, but the contract was later determined to be invalid.When
Yao decided to enter the 2002 NBA draft, a group of advisers was formed that came to be known as "Team Yao". The team consisted of Yao's negotiator, Erik Zhang;
his NBA agent, Bill Duffy; his Chinese agent, Lu Hao; University of Chicago economics professor John Huizinga; and the vice president for marketing at BDA
Sports Management, Bill Sanders. Yao was widely predicted to be picked number one overall. However, some teams were concerned about Yao's NBA eligibility
because of uncertainty over whether the CBA would let Yao play in the United States.Shortly after Wang Zhizhi refused to return to China to play for the
national team and was subsequently banned from playing for China, the CBA stipulated that Yao would have to return to play for the national team.
</item 76>

<item 77>
New England Patriots
The Patriots have appeared in the Super Bowl nine times in franchise history, the most of any team, seven of them since the arrival of head coach Bill Belichick
and quarterback Tom Brady in 2000. The Patriots have since become one of the most successful teams in NFL history, winning 14 AFC East titles in 16 seasons
since 2001, without a losing season in that period. The franchise has since set numerous notable records, including most wins in a ten - year period (126, in
2003 -- 2012), an undefeated 16 - game regular season in 2007, the longest winning streak consisting of regular season and playoff games in NFL history (a 21 -
game streak from October 2003 to October 2004), and the most consecutive division titles won by a team in NFL history (won eight straight division titles from
2009 to 2016). The team owns the record for most Super Bowls reached (seven) and won (five) by a head coach -- quarterback tandem. The Patriots are tied with
the 49ers and Cowboys for the second most Super Bowl wins with five. The Steelers are in front with six.
</item 77>

<item 78>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 78>

<item 79>
2,000-yard club
List of players with 2,000 or more rushing yards in a season No. Season Player Team Games Att. Yds. TDs Y / A Y / G Fumb. MVP OPOY HOF Retired Ref 1973 O.J.
</item 79>

<item 80>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 80>

<item 81>
Mr. Irrelevant
Mr. Irrelevant is the title bestowed each year upon the last pick of the annual National Football League draft. Although the NFL Draft dates back to 1936, the
first person to officially be given the ``Mr. Irrelevant ''title was Kelvin Kirk, pick number 487 of the 1976 draft. The current Mr. Irrelevant is Trey Quinn,
former wide receiver for the SMU Mustangs football team, who was picked 256th by the Washington Redskins in the 2018 draft.
</item 81>

<item 82>
Sebastian Janikowski
On October 19, 2008, Janikowski broke his own Raiders team record, making a 57 - yard field goal in overtime to defeat the New York Jets, 16 -- 13, the longest
overtime field goal in NFL history. On December 27, 2009, he again broke his own team record by kicking a 61 - yard field goal against the Cleveland Browns
before halftime. On December 26, 2010, Janikowski converted a 59 - yard field goal in the second quarter of a home game against the Indianapolis Colts making
him the second player with two 59 + yard field goals (Morten Andersen). On January 3, 2010, Janikowski reached his 1,000 th career point with a 39 - yard field
goal against the Baltimore Ravens. He is the highest scoring player in Raiders history.
</item 82>

<item 83>
Bob McNair
Robert C. McNair (born 1937) is an American businessman, philanthropist, and the owner of the Houston Texans of the National Football League (NFL).
</item 83>

<item 84>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 84>

<item 85>
Batting average
Ty Cobb holds the record for highest career batting average with. 366, 9 points higher than Rogers Hornsby who has the second highest average in history at.
358. The record for lowest career batting average for a player with more than 2,500 at - bats belongs to Bill Bergen, a catcher who played from 1901 to 1911 and
recorded a. 170 average in 3,028 career at - bats. The modern - era record for highest batting average for a season is held by Napoleon Lajoie, who hit. 426 in
1901, the first year of play for the American League. The modern - era record for lowest batting average for a player that qualified for the batting title is
held by Rob Deer, who hit. 179 in 1991. While finishing six plate appearances short of qualifying for the batting title, Adam Dunn of the Chicago White Sox hit.
159 for the 2011 season, twenty points (and 11.2%) lower than the record. The highest batting average for a rookie was. 408 in 1911 by Shoeless Joe Jackson.
</item 85>

<item 86>
List of Major League Baseball career strikeouts by batters leaders
Reggie Jackson holds the record for the most career strikeouts by a batter with 2,597. Jim Thome (2,548), Adam Dunn (2,379), Sammy Sosa (2,306), Alex Rodriguez
(2,287) and Andres Galarraga (2,003) are the only other hitters to strikeout over 2,000 times.
</item 86>

<item 87>
LeBron James
LeBron Raymone James Sr. (/ ləˈbrɒn /; born December 30, 1984) is an American professional basketball player for the Los Angeles Lakers of the National
Basketball Association (NBA). Often considered the best basketball player in the world and regarded by some as the greatest player of all time, James' NBA
accomplishments are extensive and include four NBA Most Valuable Player Awards, three NBA Finals MVP Awards, two Olympic gold medals, three All - Star Game MVP
awards, and an NBA scoring title. He is the all - time NBA playoffs scoring leader and has amassed fourteen NBA All - Star Game appearances, twelve All - NBA
First Team designations, and five All - Defensive First Team honors.
</item 87>

<item 88>
List of Premier League players
The first player to reach the milestone was midfielder Gary Speed, in representation of Leeds United, Everton, Newcastle United and Bolton Wanderers; his 500th
match was Bolton's 4 -- 0 win over West Ham United on 9 December 2006. Speed held the record for most appearances until 14 February 2009, when goalkeeper David
James played his 536th match, for Portsmouth against his former team Manchester City. James ended with 572 appearances, a record which was broken by Ryan Giggs
on 14 May 2011, having played all of his matches for Manchester United. On 25 September 2017, Gareth Barry broke Giggs' record by playing his 633rd match, West
Bromwich Albion's 2 -- 0 loss at Arsenal.
</item 88>

<item 89>
Clay Matthews Jr.
He was also the oldest player to record a sack at 40 years, 282 days. Matthews was one of the first players to negotiate a large contract going into the NFL.
</item 89>

<item 90>
Dorian Smith
Undrafted after two years at Oregon State University, Smith spent three weeks on the Winnipeg Blue Bombers' practice roster in 2008. On February 27, 2009, Smith
signed as a free agent with the Blue Bombers and played 36 games for the blue and gold. He recorded 8 sacks in his rookie season in 2009 and was the Bombers in
2010 when they led the CFL in sacks.
</item 90>

<item 91>
2,000-yard club
MVP OPOY HOF Retired Ref 1973 O.J. Simpson Buffalo Bills 14 332 2,003 12 6.0 143.1 7 Yes Yes 1985 Yes 1984 Eric Dickerson Los Angeles Rams 16 379 2,105 14 5.6
131.6 14 No No 1999 Yes 1997 Barry Sanders Detroit Lions 16 335 2,053 11 6.1 128.3 Yes Yes Yes 1998 Terrell Davis Denver Broncos 16 392 2,008 21 5.1 125.5 Yes
Yes 2017 Yes 5 2003 Jamal Lewis Baltimore Ravens 16 387 2,066 14 5.3 129.1 8 No Yes No Yes 6 2009 Chris Johnson Tennessee Titans 16 358 2,006 14 5.6 125.4 No
Yes N / E No 7 2012 Adrian Peterson Minnesota Vikings 16 348 2,097 12 6.0 131.1 Yes Yes N / E No
</item 91>

<item 92>
List of National Basketball Association annual scoring leaders
At 21 years and 197 days, Durant is the youngest scoring leader in NBA history, averaging 30.1 points in the 2009 -- 10 season. Russell Westbrook led the league
with an average of 31.6 points in the 2016 -- 17 season, when he also became the second NBA player to average a triple - double in a season. The most recent
champion is James Harden.
</item 92>

<item 93>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 93>

<item 94>
List of National Football League attendance figures
The National Football League is the largest live spectator sporting league in the world (excluding auto racing) in terms of average attendance. As of 2015, the
NFL averaged 68,400 live spectators per game, and 17,510,312 total for the season.
</item 94>

<item 95>
List of Major League Baseball single-game grand slam leaders
Every team which had a player hit two grand slams won their milestone games. These games have resulted in other single - game MLB records being set due to the
extreme offensive performance. Lazzeri, for example, proceeded to hit a third home run in the game and finished with a total of eleven runs batted in, an
American League record. Fernando Tatís became the only player to hit two grand slams in the same inning, when he attained the milestone, slugging two in the
third inning for the St. Louis Cardinals on April 23, 1999. In achieving the feat, he also set a new major league record with eight runs batted in a single
inning.
</item 95>

<item 96>
Kobe Bryant
5 × NBA champion (2000 -- 2002, 2009, 2010) 2 × NBA Finals MVP (2009, 2010) NBA Most Valuable Player (2008) 18 × NBA All - Star (1998, 2000 -- 2016) 4 × NBA All
- Star Game MVP (2002, 2007, 2009, 2011) 11 × All - NBA First Team (2002 -- 2004, 2006 -- 2013) 2 × All - NBA Second Team (2000, 2001) 2 × All - NBA Third Team
(1999, 2005) 9 × NBA All - Defensive First Team (2000, 2003, 2004, 2006 -- 2011) 3 × NBA All - Defensive Second Team (2001, 2002, 2012) 2 × NBA scoring champion
(2006, 2007) NBA Slam Dunk Contest champion (1997) NBA All - Rookie Second Team (1997) Naismith Prep Player of the Year (1996)
</item 96>

<item 97>
Ted Laurent
Ted Laurent (born January 1, 1988) is a Canadian football defensive lineman who is currently a member of the Hamilton Tiger-Cats of the Canadian Football
League. He was drafted in the second round in the 2011 CFL supplemental draft, costing the Edmonton Eskimos a second round draft choice in the 2012 CFL Draft.
He signed with the team on June 2, 2011. He played college football with the Ole Miss Rebels. He was awarded the Lew Hayman Trophy in 2014 for being the most
outstanding Canadian player in the East Division.
</item 97>

<item 98>
Daniel Tupou
Daniel Tupou (born 17 June 1991) is a professional rugby league footballer who plays on the for the Sydney Roosters in the NRL. An Australian and Tongan
international, New South Wales State of Origin, City Origin and Prime Minister's XIII representative, he won the 2013 and 2018 NRL Premierships with the
Roosters.
</item 98>

<item 99>
Hugo Casillas
Hugo Casillas (born December 8, 1981 in Guadalajara, Jalisco) is a Mexican soccer player who currently plays defense for Anaheim Bolts of the Professional Arena
Soccer League.
</item 99>
=== END ITEM id=3cbd971583e5f439 ===

=== ITEM id=81c08124d98e07f2 ===
Gold sentences and facts:
Sentence 0: The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch Library in downtown Yuma.
  Fact 0.0: The Yuma County Library District serves the population of Yuma County, Arizona.
  Fact 0.1: The Yuma County Library District today consists of the nearly 80,000 square foot Main Library located in Yuma.
  Fact 0.2: The Yuma County Library District has branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll.
  Fact 0.3: The first Yuma Library was a Carnegie library.
  Fact 0.4: The first Yuma Library opened February 24, 1921.
  Fact 0.5: The first Yuma Library opened with 1,053 volumes.
  Fact 0.6: The first Yuma Library had seating for 20 persons.
  Fact 0.7: The Yuma Carnegie Library is located in Sunset Park.
  Fact 0.8: The Yuma Carnegie Library underwent several expansions and renovations over the years.
  Fact 0.9: The Yuma Carnegie Library underwent a $4.2 million renovation completed in 2009.
  Fact 0.10: The Yuma Carnegie Library still operates today as the Heritage Branch Library in downtown Yuma.
Sentence 1: The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010 census.
  Fact 1.0: The City of Yuma is a Home Rule Municipality.
  Fact 1.1: The City of Yuma is the most populous city in Yuma County, Colorado, United States.
  Fact 1.2: The population of the City of Yuma was 3,524 at the 2010 census.
Sentence 2: Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix. It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
  Fact 2.0: Tucson is located 118 mi (190 km) southeast of Phoenix.
  Fact 2.1: Tucson is located 60 mi (97 km) north of the United States - Mexico border.
  Fact 2.2: The 2010 United States Census puts Tucson's population at 520,116.
  Fact 2.3: The 2010 United States Census puts Tucson's metropolitan area population at 980,263.
  Fact 2.4: In 2009, Tucson ranked as the 32nd largest city in the United States.
  Fact 2.5: In 2009, Tucson ranked as the 52nd largest metropolitan area in the United States.
  Fact 2.6: Tucson is a major city in the Arizona Sun Corridor.
  Fact 2.7: Tucson is the largest city in southern Arizona.
  Fact 2.8: Tucson is the second largest city in Arizona after Phoenix.
  Fact 2.9: Tucson is the largest city in the area of the Gadsden Purchase.
  Fact 2.10: As of 2015, the Greater Tucson Metro area has exceeded a population of 1 million.
Sentence 3: Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
  Fact 3.0: Tracks include Tucson Raceway Park and Rillito Downs.
  Fact 3.1: Tucson Raceway Park hosts NASCAR-sanctioned auto racing events.
  Fact 3.2: Tucson Raceway Park is one of only two asphalt short tracks in Arizona.
  Fact 3.3: Rillito Downs is an in-town destination on weekends in January and February each year.
  Fact 3.4: Rillito Downs is a historic track.
  Fact 3.5: Rillito Downs held the first organized quarter horse races in the world.
  Fact 3.6: Quarter horses are still racing at Rillito Downs.
  Fact 3.7: The Rillito Downs racetrack is threatened by development.
  Fact 3.8: The Moltacqua racetrack was another historic horse racetrack.
  Fact 3.9: The Moltacqua racetrack was located on what is now Sabino Canyon Road and Vactor Ranch Trail.
  Fact 3.10: The Moltacqua racetrack no longer exists.

Retrieved items:
<item 1>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 1>

<item 2>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 2>

<item 3>
Yuma County Library District
The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main
Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie
library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions
and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch
Library in downtown Yuma.
</item 3>

<item 4>
Yuma, Colorado
The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010
census.
</item 4>

<item 5>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 5>

<item 6>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 6>

<item 7>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 7>

<item 8>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 8>

<item 9>
Leisure World, Arizona
Leisure World Arizona is a gated, resort style adult community located in Mesa, Arizona. The community is located about one mile north of U.S. Route 60 on Power
Road. The community is bounded by Southern Avenue, Broadway and Power Roads and the Roosevelt Water Conservation District Canal on the west. The Superstition
Mountains to the east serve as a backdrop to Leisure World Arizona. It is near three major freeway systems.
</item 9>

<item 10>
Gadsden, Arizona
Gadsden is a census-designated place (CDP) in Yuma County, Arizona, United States. The population was 953 at the 2000 census. It is part of the Yuma
Metropolitan Statistical Area.
</item 10>
=== END ITEM id=81c08124d98e07f2 ===
