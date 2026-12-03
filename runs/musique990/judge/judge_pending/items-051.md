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

=== ITEM id=f1eb3677ddbaf1b8 ===
Gold sentences and facts:
Sentence 0: Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring, Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville, Massachusetts) 18 Richard Stahl Baltimore Orioles Newton County HS (Covington, Georgia) 19 Alex Ríos Toronto Blue Jays OF San Pedro Martin HS (Guaynabo, PR) 20 Vince Faison San Diego Padres OF Toombs County HS (Lyons, Georgia) 21 Larry Bigbie Baltimore Orioles OF Ball State University 22 Matt Ginter Chicago White Sox Mississippi State University 23 Keith Reed Baltimore Orioles OF Providence College 24 Kurt Ainsworth San Francisco Giants Louisiana State University 25 Mike MacDougal Kansas City Royals Wake Forest University 26 Ben Christensen Chicago Cubs Wichita State University 27 David Walling New York Yankees University of Arkansas 28 Gerik Baxter San Diego Padres Edmonds Woodway HS (Edmonds, Washington) 29 Omar Ortíz San Diego Padres University of Texas - Pan American 30 Chance Caple St. Louis Cardinals Texas A&M University
  Fact 0.0: Josh Hamilton was a pick of the Tampa Bay Devil Rays, position OF, from Athens Drive HS (Raleigh, North Carolina).
  Fact 0.1: Josh Beckett was a pick of the Florida Marlins from Spring HS (Spring, Texas).
  Fact 0.2: Eric Munson was a pick of the Detroit Tigers from the University of Southern California.
  Fact 0.3: Corey Myers was a pick of the Arizona Diamondbacks, position SS, from Desert Vista HS (Phoenix, Arizona).
  Fact 0.4: Pick 5 was B.J. Garbe of the Minnesota Twins, position OF, P, from Moses Lake HS (Moses Lake, Washington).
  Fact 0.5: Pick 6 was Josh Girdley of the Montreal Expos from Jasper HS (Jasper, Texas).
  Fact 0.6: Pick 7 was Kyle Snyder of the Kansas City Royals from the University of North Carolina.
  Fact 0.7: Pick 8 was Bobby Bradley of the Pittsburgh Pirates from Wellington Community HS (Wellington, Florida).
  Fact 0.8: Pick 9 was Barry Zito of the Oakland Athletics from the University of Southern California.
  Fact 0.9: Pick 10 was Ben Sheets of the Milwaukee Brewers from Northeast Louisiana University.
  Fact 0.10: Pick 11 was Ryan Christianson of the Seattle Mariners from Arlington HS (Riverside, California).
  Fact 0.11: Pick 12 was Brett Myers of the Philadelphia Phillies from Englewood Senior HS (Jacksonville, Florida).
  Fact 0.12: Pick 13 was Mike Paradis of the Baltimore Orioles from Clemson University.
  Fact 0.13: Pick 14 was Ty Howington of the Cincinnati Reds from Hudson's Bay HS (Vancouver, Washington).
  Fact 0.14: Pick 15 was Jason Stumm of the Chicago White Sox from Centralia HS (Centralia, Washington).
  Fact 0.15: Pick 16 was Jason Jennings of the Colorado Rockies from Baylor University.
  Fact 0.16: Pick 17 was Rick Asadoorian of the Boston Red Sox, position OF, from Northbridge HS (Whitinsville, Massachusetts).
  Fact 0.17: Pick 18 was Richard Stahl of the Baltimore Orioles from Newton County HS (Covington, Georgia).
  Fact 0.18: Pick 19 was Alex Ríos of the Toronto Blue Jays, position OF, from San Pedro Martin HS (Guaynabo, PR).
  Fact 0.19: Pick 20 was Vince Faison of the San Diego Padres, position OF, from Toombs County HS (Lyons, Georgia).
  Fact 0.20: Pick 21 was Larry Bigbie of the Baltimore Orioles, position OF, from Ball State University.
  Fact 0.21: Pick 22 was Matt Ginter of the Chicago White Sox from Mississippi State University.
  Fact 0.22: Pick 23 was Keith Reed of the Baltimore Orioles, position OF, from Providence College.
  Fact 0.23: Pick 24 was Kurt Ainsworth of the San Francisco Giants from Louisiana State University.
  Fact 0.24: Pick 25 was Mike MacDougal of the Kansas City Royals from Wake Forest University.
  Fact 0.25: Pick 26 was Ben Christensen of the Chicago Cubs from Wichita State University.
  Fact 0.26: Pick 27 was David Walling of the New York Yankees from the University of Arkansas.
  Fact 0.27: Pick 28 was Gerik Baxter of the San Diego Padres from Edmonds Woodway HS (Edmonds, Washington).
  Fact 0.28: Pick 29 was Omar Ortíz of the San Diego Padres from the University of Texas - Pan American.
  Fact 0.29: Pick 30 was Chance Caple of the St. Louis Cardinals from Texas A&M University.
Sentence 1: He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988, playing five games for them in the 1989 season.
  Fact 1.0: Wilson was released by the Indians following the 1986 season.
  Fact 1.1: After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988.
  Fact 1.2: Wilson played five games for the Seattle Mariners in the 1989 season.
Sentence 2: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
  Fact 2.0: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio.
  Fact 2.1: The Cleveland Indians compete in Major League Baseball (MLB) as a member club of the American League (AL) Central division.
  Fact 2.2: The Cleveland Indians have played at Progressive Field since an unstated date.
  Fact 2.3: The Cleveland Indians' team spring training facility is at Goodyear Ballpark in Goodyear, Arizona.
  Fact 2.4: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won two World Series championships, in 1920 and 1948.
  Fact 2.5: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won 10 Central Division titles.
  Fact 2.6: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won six American League pennants.
  Fact 2.7: The Cleveland Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.

Retrieved items:
<item 1>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Cleveland Cavaliers Position Small forward League NBA (1984 - 12 - 30) December 30, 1984 (age 33) Akron,
Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron, Ohio)
NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland Cavaliers
2010 -- 2014 Miami Heat 2014 -- present Cleveland Cavaliers Career highlights and awards 3 × NBA champion (2012, 2013, 2016) 3 × NBA Finals MVP (2012, 2013,
2016) 4 × NBA Most Valuable Player (2009, 2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008,
</item 1>

<item 2>
Phenomenal Smith
John Francis "Phenomenal" Smith (December 12, 1864 – April 3, 1952), born as John Francis Gammon, was an American professional baseball player and
player-manager from 1884 to 1905. He played eight seasons in Major League Baseball, principally as a pitcher, for six different clubs.
</item 2>

<item 3>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 3>

<item 4>
Josh Anderson (baseball)
Joshua Aaron Anderson (born August 10, 1982) is an American retired Major League Baseball (MLB) outfielder. He played college baseball at Eastern Kentucky
University and was drafted in the 4th round of the 2003 Major League Baseball Draft by the Houston Astros.
</item 4>

<item 5>
Elston Howard
Elston Howard Catcher / Left fielder Born: (1929 - 02 - 23) February 23, 1929 St. Louis, Missouri Died: December 14, 1980 (1980 - 12 - 14) (aged 51) New York
City, New York Batted: Right Threw: Right MLB debut April 14, 1955, for the New York Yankees Last MLB appearance September 29, 1968, for the Boston Red Sox MLB
statistics Batting average. 274 Home runs 167 Runs batted in 762 Teams As player New York Yankees (1955 -- 1967) Boston Red Sox (1967 -- 1968) As coach New York
Yankees (1969 -- 1979) Career highlights and awards 12 × All - Star (1957, 1958, 19592 -- 1965) 6 × World Series champion (1956, 1958, 1961, 1962, 1977, 1978)
AL MVP (1963) 2 × Gold Glove Award (1963, 1964) New York Yankees # 32 retired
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
Ichiro Suzuki
Ichiro Suzuki / ˈiːtʃɪroʊ suːˈzuːki / (鈴木一朗, Suzuki Ichirō, born October 22, 1973), often referred to mononymously as Ichiro (イチロー, Ichirō), is a Japanese
professional baseball outfielder. With 27 seasons combined in top - level professional leagues, he spent the bulk of his career with two teams: nine seasons
with the Orix Blue Wave of Nippon Professional Baseball (NPB) in Japan, where he began his career, and 12 with the Seattle Mariners of Major League Baseball
(MLB) in the United States. After playing for the Mariners, he played two and a half seasons in MLB with the New York Yankees before signing with the Miami
Marlins. Ichiro played three seasons with the Marlins before returning to the Mariners in 2018. Ichiro established a number of batting records, including MLB's
single - season record for hits with 262. He achieved 10 consecutive 200 - hit seasons, the longest streak by any player in history.
</item 7>

<item 8>
Aaron Edwards
On 25 November 2006 the North Melbourne Football Club selected Aaron Edwards in the 2006 AFL Draft with their sixth round selection (82nd overall pick)
effectively giving Edwards a second chance at elite level.
</item 8>

<item 9>
1999 Major League Baseball draft
Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring,
Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe
Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University
of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern
California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett
Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds
Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor
University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville,
</item 9>

<item 10>
John Wehner
John Wehner Utility player Born: (1967 - 06 - 29) June 29, 1967 (age 50) Pittsburgh, Pennsylvania Batted: Right Threw: Right MLB debut July 17, 1991, for the
Pittsburgh Pirates Last MLB appearance July 27, 2001, for the Pittsburgh Pirates MLB statistics Batting average. 249 Home runs Runs batted in 54 Teams
Pittsburgh Pirates (1991 -- 1996) Florida Marlins (1997 -- 1998) Pittsburgh Pirates (1999 -- 2001) Career highlights and awards World Series Championship (1997)
Hit the final home run and recorded the final out in Three Rivers Stadium MLB record 99 consecutive games without an error at 3rd base
</item 10>

<item 11>
Doug Williams (quarterback)
Douglas Lee Williams (born August 9, 1955) is a former American football quarterback and former head coach of the Grambling State Tigers football team. Williams
is known for his remarkable performance with the Washington Redskins in Super Bowl XXII against the Denver Broncos. Williams, who was named the Super Bowl MVP,
passed for a Super Bowl record 340 yards and four touchdowns, with one interception. He was the first African - American starting quarterback to win a Super
Bowl. Williams also became the first player in Super Bowl history to pass for four touchdowns in a single quarter, and four in a half. Williams is now a team
executive for the Redskins, being hired for that role in 2014.
</item 11>

<item 12>
Chris Thompson (running back)
Chris Thompson (born October 20, 1990) is an American football running back for the Washington Redskins of the National Football League (NFL). He played college
football at Florida State University, and was drafted by the Redskins in the fifth round of the 2013 NFL Draft.
</item 12>

<item 13>
Major League Baseball draft
The first amateur draft was held in 1965. Unlike most sports drafts, the first - year player draft is held mid-season, in June. Another distinguishing feature
of this draft in comparison with those of other North American major professional sports leagues is its sheer size: under the current collective bargaining
agreement the draft lasts 40 rounds, plus compensatory picks. In contrast, the NFL draft lasts for seven rounds (a maximum of 256 selections), the NHL entry
draft lasts seven rounds and roughly 215 picks, and the NBA draft lasts for only two rounds (60 selections).
</item 13>

<item 14>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 14>

<item 15>
Darrent Williams
Darrent Demarcus Williams (September 27, 1982 – January 1, 2007) was an American football player for the Denver Broncos of the National Football League. After
attending high school in Fort Worth, Texas, Williams played football at Oklahoma State University. He was a second-round draft pick by the Broncos in 2005.
Williams was killed in a drive-by shooting the day after he finished his second season with the Broncos.
</item 15>

<item 16>
William Wilkinson (footballer)
William H. Wilkinson was a footballer who made 29 appearances in the Football League playing for Rotherham Town and Lincoln City in the 1890s. A goalkeeper, he
also played non-league football for South Shore, Chatham and Gravesend United.
</item 16>

<item 17>
Ted Laurent
Ted Laurent (born January 1, 1988) is a Canadian football defensive lineman who is currently a member of the Hamilton Tiger-Cats of the Canadian Football
League. He was drafted in the second round in the 2011 CFL supplemental draft, costing the Edmonton Eskimos a second round draft choice in the 2012 CFL Draft.
He signed with the team on June 2, 2011. He played college football with the Ole Miss Rebels. He was awarded the Lew Hayman Trophy in 2014 for being the most
outstanding Canadian player in the East Division.
</item 17>

<item 18>
Preki
Louis Storm. He played two seasons in St. Louis before being bought by Everton manager Howard Kendall for GBP 100,000 in the summer of 1992 following a trial.
He made 53 appearances for the Blues, 28 of those as a substitute. In June 1994, Preki signed with the San Jose Grizzlies of the Continental Indoor Soccer
League where he rejoined Bob McNab from his Tacoma days. He played eight games, scoring sixteen goals, before returning to England in August 1994 to play for
Portsmouth. On July 5, 1995, the Grizzlies purchased Preki's contract from Portsmouth. He was the CISL's second leading scorer and league MVP.
</item 18>

<item 19>
Don McCormack
Donald Ross McCormack (born September 18, 1955 in Omak, Washington) is a former professional baseball player and coach. He was a fourth round draft pick in the
1974 Major League Baseball Draft, by the Philadelphia Phillies. On September 30, 1980, the 25-year-old McCormack made his major league debut with the Phillies.
However, he would end up playing only 5 games total in the majors (in 1980 and 1981 with the Phillies), while spending most of nine years playing in the minor
leagues in the Philadelphia and Detroit Tigers farm systems.
</item 19>

<item 20>
Phillip Buffington
Phillip Buffington (born December 27, 1986) is an American soccer player who has played for Mississippi Brilla, Dandaloo Lions FC, and Harrisburg City Islanders
professionally. He currently coaching at Jackson Academy in Mississippi. He is the older brother of infamous Liverpool fan, Will Buffington.
</item 20>

<item 21>
Doug Williams (quarterback)
Douglas Lee Williams (born August 9, 1955) is a former American football quarterback and former head coach of the Grambling State Tigers football team. Williams
is known for his remarkable performance in Super Bowl XXII. Williams, who was named the Super Bowl MVP, passed for a Super Bowl record 340 yards and four
touchdowns, with one interception. He was the first African - American starting quarterback to win a Super Bowl. Williams also became the first player in Super
Bowl history to pass for four touchdowns in a single quarter, and four in a half. Williams is now a team executive for the Redskins, being hired for that role
in 2014.
</item 21>

<item 22>
Jeff Yorga
Jeff Yorga (born October 31, 1981 in Moose Jaw, Saskatchewan) was a Canadian Football League offensive lineman for the Toronto Argonauts. He was signed as a
free agent by the Argonauts on February 21, 2006. Prior to joining the Argonauts, Yorga played for the University of Regina Rams and the Regina Thunder.
</item 22>

<item 23>
Tony Peña
410 Teams As player Pittsburgh Pirates (1980 -- 1986) St. Louis Cardinals (1987 -- 1989) Boston Red Sox (1990 -- 1993) Cleveland Indians (1994 -- 1996) Chicago
White Sox (1997) Houston Astros (1997) As manager Kansas City Royals (2002 -- 2005) As coach New York Yankees (2006 -- 2017) Career highlights and awards 5 ×
All - Star (1982, 1984 -- 1986, 1989) World Series champion (2009) 4 × Gold Glove Award (1983 -- 1985, 1991) AL Manager of the Year (2003) Member of the
Caribbean Baseball Hall of Fame Induction 2016
</item 23>

<item 24>
Master P
Percy had a contract with two different NBA teams in the late 1990s: the Charlotte Hornets during the 1998 pre-season, and the Toronto Raptors in 1999
pre-season. However, Miller would n't play for either team after the conclusions of each pre-season. He also played in the Continental Basketball Association
(CBA) for the Fort Wayne Fury and the International Basketball League (1999 - 2001) for the San Diego Stingrays. In 2004, he played for the ABA's Las Vegas
Rattlers and Long Beach Jam. He took part in the 2008 McDonald's NBA All - Star Celebrity Game and scored 17 points.
</item 24>

<item 25>
Bill Symons
Bill Symons (born June 14, 1943 in Nucla, Colorado) is a former professional Canadian football running back with the Toronto Argonauts of the Canadian Football
League.
</item 25>

<item 26>
Scott Lamphear
Scott Lamphear is a retired American soccer defender and coach. He was a 1995 first team All American and the team MVP on the 1995
</item 26>

<item 27>
Jim McIntyre (basketball)
Reverend James McIntyre (1927 – December 10, 2005) was an American basketball player for the University of Minnesota from 1945–46 to 1948–49. A native of
Minneapolis, Minnesota, he led Patrick Henry High School to two state championships before becoming a two-time consensus All-American at Minnesota. McIntyre is
recognized as being the University of Minnesota's first true "big man." Standing at and playing the center position, he was especially large for players of the
late 1940s era. During his career, he was a two-time First Team All-Big Ten Conference and one-time Second Team All-Big Ten selection. McIntyre scored
1,223 points and had set a then-single season Minnesota scoring record of 360 points.
</item 27>

<item 28>
Tony Jaros
A 6'3" (1.90 m) forward/guard from the University of Minnesota, Jaros played four seasons (1946–1947; 1948–1951) in the Basketball Association of
America/National Basketball Association as a member of the Chicago Stags and Minneapolis Lakers. He averaged 5.4 points per game in his BAA/NBA career and won
two league championships with the Lakers. He also spent one season in the National Basketball League with the Lakers (1947–1948), winning the NBL title that
season.
</item 28>

<item 29>
Ryan Robertson
Ryan Robertson (born October 2, 1976) is an American former professional basketball player who was selected by the Sacramento Kings in the 2nd round (45th pick)
of the 1999 NBA Draft. He played college basketball at Kansas University under coach Roy Williams. He scored a career high 31 points in a second round loss to
Kentucky in the 1999 NCAA Tournament.
</item 29>

<item 30>
Tim Scott (baseball)
Drafted by the Los Angeles Dodgers in the 2nd round of the 1984 MLB amateur draft, Scott made his Major League Baseball debut with the San Diego Padres on June
25, 1991. His final game in the major leagues came on July 2, 1997. His first professional season was in 1984, playing for Los Angeles' rookie league Great
Falls Dodgers. He played his last professional season in 2001, playing for the New York Yankees' Triple-A Columbus Clippers.
</item 30>

<item 31>
Wilson Phillips
Wilson Phillips is an American vocal group consisting of Carnie Wilson, Wendy Wilson, and Chynna Phillips, the daughters, respectively, of Brian Wilson of The
Beach Boys and of John and Michelle Phillips of The Mamas & the Papas.
</item 31>

<item 32>
Frank Kudelka
Frank Carl Kudelka (June 25, 1925 - May 4, 1993), nicknamed Apples, was an American National Basketball Association (NBA) player. In his first two years at
Saint Mary's College of California, Kudelka averaged 18.1 points per game. Once the shotclock was introduced to college basketball in his junior season, Frank
averaged 20.4 points per game. He was the nation's fourth leading scorer. As a senior at Saint Mary's, Frank averaged 16.2 points per game. He was also named an
All-American basketball player by the Helms Foundation after his senior season. Frank made his NBA debut in the 1949-50 NBA season for the Chicago Stags. In his
first NBA season, Frank averaged 6.7 points and 2.0 assists per game. Frank played four seasons in the NBA with the Stags, Washington Capitols, Boston Celtics,
Baltimore Bullets and Philadelphia Warriors. In his NBA career, Frank averaged 7.2 points, 3.2 rebounds, and 2.1 assists per game.
</item 32>

<item 33>
NFL (video game)
NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
</item 33>

<item 34>
Mr. Irrelevant
Mr. Irrelevant is the title bestowed each year upon the last pick of the annual National Football League draft. Although the NFL Draft dates back to 1936, the
first person to officially be given the ``Mr. Irrelevant ''title was Kelvin Kirk, pick number 487 of the 1976 draft. The current Mr. Irrelevant is Trey Quinn,
former wide receiver for the SMU Mustangs football team, who was picked 256th by the Washington Redskins in the 2018 draft.
</item 34>

<item 35>
Clarence Behling
Clarence Roy "Dick" Behling (March 16, 1916 in Berlin, Ontario – July 24, 1994) is a former professional hockey player that played for the Detroit Red Wings in
the NHL. He also played for the Kitchener-Waterloo Dutchmen, the Indianapolis Capitals, the Detroit Holzbaugh-Fords, the Harringay Greyhounds and the Baltimore
Orioles.
</item 35>

<item 36>
Great American Ball Park
Statistic Player (s) / Team First game vs. Pittsburgh Pirates First hit Ken Griffey Jr. (a double) First home run Reggie Sanders, Pirates First Reds home run
Austin Kearns, later in the same game First ceremonial first pitch George H.W. Bush First at - bat Kenny Lofton (a ground out)
</item 36>

<item 37>
Loren Babe
The native of Pisgah, Iowa, was first signed by the New York Yankees in 1945 and was a longtime player and manager in the Bombers' minor league organization.
During his two seasons in Major League Baseball, he played for the Yankees and the Philadelphia Athletics. He was traded back to the Yankees after the 1953
season but did not play another major league game. He registered 85 hits in 382 at bats, yielding a .223 batting average. He batted left-handed, threw
right-handed, stood tall and weighed .
</item 37>

<item 38>
Al Michaels (American football)
After attending Ohio State University, he joined the Akron Pros of the National Football League, and played a total of 14 games for the team in the 1923 and
1924 seasons, earning first-team All-Pro honors in 1923. In 1925, he played for the Cleveland Bulldogs, appearing in all 14 of the team's contests. The
following year, Michaels joined the Cleveland Panthers of the new American Football League and appeared in all five games the team played before folding.
</item 38>

<item 39>
Melvin Mercedes
Melvin Mercedes (born November 2, 1990) is a Dominican former professional baseball pitcher who played in Major League Baseball (MLB) in one game for the
Detroit Tigers on August 15, 2014.
</item 39>

<item 40>
Major League Baseball draft
While many NHL, NBA, and NFL draftees will eventually reach their respective leagues, the vast majority of players selected in the first - year player draft
will never play in a single MLB game, including many first - rounders. For example, only 31 of 52 first - round draft picks in the 1997 draft eventually made a
big - league appearance, and only 13 of those 31 appeared in more than 100 games as of 2009. In 1997's sixth round, only five of the 30 players selected
eventually made a big league appearance, and only two of those five (Tim Hudson and Matt Wise) played more than 40 innings in the majors. Further illustrating
the unpredictability of the draft's middle and later rounds, none of the 30 players selected in the 18th round ever reached the major leagues, but the 19th
round eventually produced an all - star and World Series MVP, David Eckstein.
</item 40>

<item 41>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Los Angeles Lakers Position Small forward / Guard League NBA (1984 - 12 - 30) December 30, 1984 (age 33)
Akron, Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron,
Ohio) NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland
Cavaliers 2010 -- 2014 Miami Heat 2014 -- 2018 Cleveland Cavaliers 2018 -- present Los Angeles Lakers Career highlights and awards 3 × NBA champion (2012, 2013,
2016) 3 × NBA Finals MVP (2012, 2013, 2016) 4 × NBA Most Valuable Player (2009, 2010, 2012,
</item 41>

<item 42>
Gordon Jones (American football)
Gordon Jones (born July 25, 1957) is a former professional American football player who played wide receiver for five seasons for the Tampa Bay Buccaneers and
Los Angeles Rams.
</item 42>

<item 43>
Lowell Palmer
Lowell Raymond Palmer (born August 18, 1947 in Sacramento, California) is a retired American Major League Baseball pitcher. The right-hander was drafted by the
Philadelphia Phillies in the 1st round (6th pick) of the 1966 amateur draft (Secondary Phase). He played for the Phillies (1969–1971), St. Louis Cardinals
(1972), Cleveland Indians (1972), and San Diego Padres (1974). Palmer was called up to the Phillies after posting a 36–17 record in 3 minor league seasons, with
534 strikeouts in 516 innings pitched, and made his major league debut on June 21, 1969.
</item 43>

<item 44>
Steve Bell (soccer)
Steve Bell (born January 7, 1975) is a retired American soccer midfielder who played professionally in the Continental Indoor Soccer League and USL A-League. He
is a play-by-play soccer broadcaster and sideline reporter for the Fox Soccer Channel.
</item 44>

<item 45>
Clay Matthews Jr.
Matthews was drafted by the Browns out of the University of Southern California with the 12th pick in the first round of the 1978 NFL Draft. Clay was a four -
time Pro Bowler for Cleveland and was a cornerstone of the defense for well over a decade. In 1984, Clay recorded 12.0 sacks. He was present at the infamous
Browns playoff losses known as Red Right 88, The Drive, and The Fumble, that kept some very good teams from appearing in a Super Bowl. One of his most memorable
moments as a Brown was in a playoff game against the Bills on January 6, 1990. Jim Kelly and the high flying Bills offense came to Cleveland for a memorable
shootout. With only seconds left in the 4th quarter and clinging to a 34 - 30 lead, Matthews intercepted a Kelly pass on the Brown's two yard line to seal a
Cleveland victory. After the 1993 season, Clay became an Atlanta Falcon. In 1995 at the age of 39, Matthews started all 16 games for the Falcons.
</item 45>

<item 46>
Yao Ming
They also said they would not let him go to the United States unless the Houston Rockets would take him first overall. After assurances from Team Yao that the
Rockets would draft Yao with their number one pick, the CBA gave permission on the morning of the draft for Yao to play in the U.S. When the Rockets selected
Yao with the first pick of the draft, he became the first international player ever to be selected first overall without having previously played U.S. college
basketball.
</item 46>

<item 47>
1999 Major League Baseball draft
Massachusetts) 18 Richard Stahl Baltimore Orioles Newton County HS (Covington, Georgia) 19 Alex Ríos Toronto Blue Jays OF San Pedro Martin HS (Guaynabo, PR) 20
Vince Faison San Diego Padres OF Toombs County HS (Lyons, Georgia) 21 Larry Bigbie Baltimore Orioles OF Ball State University 22 Matt Ginter Chicago White Sox
Mississippi State University 23 Keith Reed Baltimore Orioles OF Providence College 24 Kurt Ainsworth San Francisco Giants Louisiana State University 25 Mike
MacDougal Kansas City Royals Wake Forest University 26 Ben Christensen Chicago Cubs Wichita State University 27 David Walling New York Yankees University of
Arkansas 28 Gerik Baxter San Diego Padres Edmonds Woodway HS (Edmonds, Washington) 29 Omar Ortíz San Diego Padres University of Texas - Pan American 30 Chance
Caple St. Louis Cardinals Texas A&M University
</item 47>

<item 48>
Jim Ricca
James Emanuel "Big Jim" Ricca (October 8, 1927 – February 11, 2007) was a professional American football defensive tackle and guard for six seasons in the
National Football League for the Washington Redskins, Philadelphia Eagles and Detroit Lions.
</item 48>

<item 49>
Lee Smith (baseball)
A native of Jamestown in Bienville Parish in north Louisiana, Smith was scouted by Buck O'Neil and drafted by the Cubs in the 1975 MLB Draft. Smith was an
intimidating figure on the pitcher's mound at 6 feet, 6 inches (1.98 m) and 265 pounds (120 kg) with a 95-mile per hour (150 km/h) fastball. In , Smith set a
National League (NL) record with 47 saves for the St. Louis Cardinals, and was runner-up for the league's Cy Young Award; it was the second of three times he
led the NL in saves, and he later led the American League (AL) once while with the Baltimore Orioles in . He also set the major league career record for games
finished (802), and his 1,022 career games pitched were the third-most in history when he retired; he still holds the team records for career saves for the Cubs
(180), and he also held the Cardinals record (160) until 2006.
</item 49>

<item 50>
David Bascome
David Bascome started his First Division soccer career at the age of 16 with North Village Rams in Bermuda. At 20 years of age, he signed his first professional
contract with the Harrisburg Heat of the National Professional Soccer League, USA. After 13 seasons of professional indoor soccer, Bascome won his first
Championship during his 2003–2004 campaign with the Baltimore Blast.
</item 50>

<item 51>
Petr Šachl
Šachl was picked 128th overall in the 1996 NHL Entry Draft by New York Islanders from HC České Budějovice. He then spent a year in the Western Hockey League for
the Tri-City Americans before returning to České Budějovice. He moved to North America in 1999-00 and played one game in the West Coast Hockey League for the
Tacoma Sabercats and then played three games in the United Hockey League for the Asheville Smoke before playing 55 games of the Fort Wayne Komets in the same
league. In 2000, he was traded to Nashville Predators, and spent two seasons playing for the Milwaukee Admirals of the American Hockey League. He then moved to
Finland in the Sm-liiga for Ässät and then for SaiPa and then briefly played in Sweden's Elitserien for Brynäs IF before returning to the Czech Extraliga with
HC Liberec in 2005. On 9 October 2009, it was announced he had signed for HC Košice of the Slovak Extraliga.
</item 51>

<item 52>
Kevin Brown (catcher)
Kevin Lee Brown (born April 21, 1973) is a former Major League Baseball catcher who spent parts of seven seasons ( to ) with four MLB teams but who never got
into more than a handful of MLB games each season except for with the Toronto Blue Jays, for whom he played 52 games that season. He finished his career with a
.254 batting average with a .311 on base average and .450 slugging percentage in 85 games.
</item 52>

<item 53>
Chicago Cubs
Near the end of the first decade of the double-Bills' guidance, the Cubs won the NL pennant in 1929 and then achieved the unusual feat of winning a pennant
every three years, following up the 1929 flag with league titles in 1932, 1935, and 1938. Unfortunately, their success did not extend to the Fall Classic, as
they fell to their AL rivals each time. The '32 series against the Yankees featured Babe Ruth's "called shot" at Wrigley Field in Game 3. There were some
historic moments for the Cubs as well; In 1930, Hack Wilson, one of the top home run hitters in the game, had one of the most impressive seasons in MLB history,
hitting 56 home runs and establishing the current runs-batted-in record of 191. That 1930 club, which boasted six eventual Hall of Famers (Wilson, Gabby
Hartnett, Rogers Hornsby, George "High Pockets" Kelly, Kiki Cuyler and manager Joe McCarthy) established the current team batting average record of .309.
</item 53>

<item 54>
1998 Milwaukee Brewers season
The Milwaukee Brewers' 1998 season was the first season for the franchise as a member of the National League. The Brewers finished in fifth in the NL Central,
28 games behind the Houston Astros, with a record of 74 wins and 88 losses. Before the 1998 regular season began, two new teams -- the Arizona Diamondbacks and
Tampa Bay Devil Rays -- were added by Major League Baseball. This resulted in the American League and National League having fifteen teams. However, in order
for MLB officials to continue primarily intraleague play, both leagues would need to carry a number of teams that was divisible by two, so the decision was made
to move one club from the AL Central to the NL Central.
</item 54>

<item 55>
2001–02 WCHL season
The 2001-02 West Coast Hockey League season was the seventh season of the West Coast Hockey League, a North American minor professional league. Eight teams
participated in the regular season, and the Fresno Falcons were the league champions.
</item 55>

<item 56>
Preki
Born in Serbia, Preki played briefly for Red Star Belgrade in the old Yugoslav First League after coming from FK Čukarički Stankom where he played in their
youth team. In the summer of 1985, the Tacoma Stars head coach Bob McNab spotted Preki at an indoor tournament in Belgrade. McNab signed Preki. He played five
seasons for the Stars. During those years, he was a three-time First Team All Star, the 1988 and 1989 All Star Game MVP, led the league in assists in 1988 and
scoring in 1989 and was the 1989 MISL MVP. During the summer of 1989, Preki began to consider becoming a U.S. citizen and returning to the outdoor game in order
to make himself eligible for the U.S. national team. He played one season for Råslätts SK in Sweden in 1990. The Stars released Preki in July 1990 as part of a
salary reduction move. In August, he signed with the St. Louis Storm. He played two seasons in St.
</item 56>

<item 57>
Chandler Jones
Chandler James Jones (born February 27, 1990) is an American football outside linebacker for the Arizona Cardinals of the National Football League (NFL). Jones
was selected by the New England Patriots with the 21st overall pick of the 2012 NFL Draft. He played college football at Syracuse. He is the younger brother of
current UFC Light Heavyweight Champion Jon Jones and of former National Football League (NFL) player Arthur Jones.
</item 57>

<item 58>
Wes Schulmerich
Edward Wesley Schulmerich (August 21, 1901 – June 26, 1985) was an American Major League Baseball player from the state of Oregon. A native of the state, he
played baseball and football at what is now Oregon State University where he participated in three sports. On the football team, he played three positions and
earned the nickname of Ironhorse and all-conference honors. In baseball, he was a right-handed outfielder and after leaving school started his professional
career in the minor leagues. Schulmerich then became the first player from the school to make it to the Major Leagues, playing for three teams in the early
1930s. He is a member of the Oregon State University Sports Hall of Fame and the Oregon Sports Hall of Fame.
</item 58>

<item 59>
Lonnie Dennis
Lonnie Dennis (born December 10, 1937) is a former professional Canadian football player with the Canadian Football League's the British Columbia Lions. After
playing college football at Brigham Young University, Dennis spent his entire 9-year CFL career as an offensive lineman for the Lions. He was named CFL All-Star
in 1963 and 1964, and was a part of the Lions Grey Cup victory in 1964.
</item 59>

<item 60>
Andy Roddick
In 2015, Roddick played for the Austin Aces in World Team Tennis. This was his eighth season in World Team Tennis and the fifth team for which he has played. He
was also the 2015 Champion of the QQQ Champions Series; a feat that he repeated again in 2017.
</item 60>

<item 61>
Brandon Phillips
Brandon Phillips Phillips in 2011 Free agent Second baseman Born: (1981 - 06 - 28) June 28, 1981 (age 37) Raleigh, North Carolina Bats: Right Throws: Right MLB
debut September 13, 2002, for the Cleveland Indians MLB statistics (through September 5, 2018) Batting average. 275 Hits 2,029 Home runs 211 Runs batted in 951
Stolen bases 209 Runs 1,004 Teams Cleveland Indians (2002 -- 2005) Cincinnati Reds (2006 -- 2016) Atlanta Braves (2017) Los Angeles Angels (2017) Boston Red Sox
(2018) Career highlights and awards World Series champion (2018) 3 × All - Star (2010, 2011, 2013) 4 × Gold Glove Award (2008, 2010, 2011, 2013) Silver Slugger
Award (2011) Fielding Bible Award (2008) 30 -- 30 club (2007)
</item 61>

<item 62>
Tim Costo
Costo was a first round draft pick (8th overall) in the 1990 Amateur Draft. He was drafted by the Cleveland Indians. He had a nine-year minor League career, in
the farm system for the Indians, the Cincinnati Reds, the St. Louis Cardinals, and the Toronto Blue Jays. He lives in Chattanooga, Tennessee where he is the
Head Baseball coach at The McCallie School.
</item 62>

<item 63>
Milwaukee Badgers
The Milwaukee Badgers were a professional American football team, based in Milwaukee, Wisconsin, that played in the National Football League from 1922 to 1926.
The team played its home games at Athletic Park, later known as Borchert Field, on Milwaukee's north side. The team was notable for having a large number of
African-American players for the time.
</item 63>

<item 64>
Erik Jensen (American football)
Erik Jensen (born October 11, 1980 in Appleton, Wisconsin) is a former American football tight end of the National Football League. He was drafted by the St.
Louis Rams in the seventh round of the 2004 NFL Draft. He played college football at Iowa. Jensen was also a member of the San Francisco 49ers, Pittsburgh
Steelers, Dallas Cowboys and Cincinnati Bengals.
</item 64>

<item 65>
Arena Football League
Plans for arena football were put on hold in 1982 as the United States Football League was launched. Foster left the NFL to accept a position in the USFL. He
eventually became executive vice-president with the Chicago Blitz, where he returned to his concept of arena football. In 1983, he began organizing the test
game in his spare time from his job with the Blitz. By 1985, the USFL had ceased football operations and he began devoting all his time to arena football, and
on April 27, 1986, his concept was realized when the test game was played.
</item 65>

<item 66>
List of National Football League annual sacks leaders
Year Player Sacks Team 1982 Doug Martin * 11.5 Minnesota Vikings Mark Gastineau * 19.0 New York Jets 1984 Mark Gastineau * 22.0 New York Jets 1985 Richard Dent
17.0 Chicago Bears 1986 Lawrence Taylor 20.5 New York Giants Reggie White 21.0 Philadelphia Eagles Reggie White 18.0 Philadelphia Eagles Chris Doleman 21.0
Minnesota Vikings Derrick Thomas 20.0 Kansas City Chiefs 1991 Pat Swilling 17.0 New Orleans Saints Clyde Simmons 19.0 Philadelphia Eagles Neil Smith 15.0 Kansas
City Chiefs Kevin Greene 14.0 Pittsburgh Steelers 1995 Bryce Paup 17.5 Buffalo Bills Kevin Greene 14.5 Carolina Panthers John Randle 15.5 Minnesota Vikings 1998
Michael Sinclair 16.5 Seattle Seahawks 1999 Kevin Carter 17.0 St.
</item 66>

<item 67>
Tom Boswell
A 6'9" (2.06 m) forward/center from the University of South Carolina, Boswell played six seasons (1975–1980;1983–1984) in the National Basketball Association as
a member of the Boston Celtics, Denver Nuggets, and Utah Jazz. He averaged 7.7 points per game in his NBA career and won an NBA Championship with Boston in
1976.
</item 67>

<item 68>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 68>

<item 69>
Arthur James (footballer)
Arthur James (January 1855 – June 1911) was an English footballer who played as an outside right for Small Heath Alliance, later to become Birmingham City, from
the foundation of the club in 1875 until his career was ended by injury in 1887.
</item 69>

<item 70>
Bob Schmitz
Robert Joseph Schmitz (September 10, 1938 – June 8, 2004) was an American football linebacker who played professionally in the National Football League for the
Pittsburgh Steelers. Schmitz graduated from New Holstein High School in New Holstein, Wisconsin. He then went on to initially attend college at University of
Wisconsin–Madison, then at Montana State University where he earned a Bachelor's degree in Business Administration.
</item 70>

<item 71>
Paul Rowe (Canadian football)
Born in Victoria, British Columbia, he played for the Calgary Bronks (1938 to 1940) and Calgary Stampeders (1945 to 1950). He was captain of the team when
Calgary won the Grey Cup in 1948 and played in the finals in 1949. In 1948, he was awarded the Dave Dryburgh Memorial Trophy.
</item 71>

<item 72>
Jim Cornelison
James Cornelison (born June 20, 1964) is a professional singer who sings ``The Star - Spangled Banner ''and`` O Canada'' at the beginning of home games for the
Chicago Blackhawks and he is accompanied by organist Frank Pellico. Cornelison started singing the anthem for the Blackhawks part - time in 1996; he has been
singing the national anthem for the Blackhawks full - time since 2007. He has also performed the anthem before Chicago Bears home games at Soldier Field during
the 2010 - 11 NFL playoffs, as well as the 2011 season opener against the Atlanta Falcons, which fell on the tenth anniversary of the September 11 attacks.
</item 72>

<item 73>
Tom Brady
Brady played college football for the University of Michigan from 1995 to 1999. He was a backup quarterback for his first two years, while teammate and future
NFL quarterback Brian Griese led the 1997 Wolverines to an undefeated season, which was capped by a victory in the Rose Bowl and a share of the national
championship. When he enrolled at Michigan, Brady was seventh on the depth chart, and he had an intense struggle to get some playing time. At one point, Brady
hired a sports psychologist to help him cope with frustration and anxiety, and even considered transferring to California. He worked closely with assistant
athletic director Greg Harden, who met with Brady every week to build his confidence and to maximize his performance on the field. Brady told 60 Minutes in
2014: ``He will always be somebody I rely on for sound advice and mentorship. He has helped me with my own personal struggles in both athletics and in life.
Greg really pushed me in a direction that I was n't sure I could go. ''
</item 73>

<item 74>
Bill Goldberg
Goldberg earned a scholarship to play for the University of Georgia Bulldogs football team where he served as a defensive tackle. He was taken by the Los
Angeles Rams in the 11th round, with the 302nd overall selection, in the 1990 NFL draft.
</item 74>

<item 75>
Leonard Thompson (American football)
Leonard Irwin Thompson (born July 28, 1952 in Oklahoma City, Oklahoma) is a former American football wide receiver in the National Football League who spent his
entire NFL career with the Detroit Lions (1975–1986).
</item 75>

<item 76>
Adam Timmerman
He played for the Green Bay Packers and St. Louis Rams between 1995 and 2006. A Second-team All-Pro selection in 2001, Timmerman went to four Super Bowls in his
career, winning Super Bowl XXXI with the Packers and Super Bowl XXXIV with the Rams.
</item 76>

<item 77>
Super Bowl XXXII
Super Bowl XXXII was an American football game played between the National Football Conference (NFC) champion Green Bay Packers (who were defending their Super
Bowl XXXI championship) and the American Football Conference (AFC) champion Denver Broncos to decide the National Football League (NFL) champion for the 1997
season. The Broncos defeated the Packers by the score of 31–24. The game was played on January 25, 1998 at Qualcomm Stadium in San Diego, California, the second
time that the Super Bowl was held in that city. Super Bowl XXXII also made Qualcomm Stadium the only stadium in history to have the Super Bowl and the World
Series in the same year.
</item 77>

<item 78>
Chuck Ramsey
Lowell Wallace "Chuck" Ramsey (born February 24, 1952 in Rock Hill, South Carolina), is a former American football player, who was a punter with the New York
Jets for eight seasons. Previously he played with the Chicago Fire of the World Football League.
</item 78>

<item 79>
Adam Burt
Burt played four seasons for the Ontario Hockey League's North Bay Centennials before joining the Whalers organization. He made his NHL debut for Hartford in
the 1988–89 season, and he remained with the franchise through its transformation into the Carolina Hurricanes in 1997. Burt parted ways with the Hurricanes on
March 6, 1999, when he was traded to the Philadelphia Flyers in exchange for Andrei Kovalenko. Burt played his final NHL season with the Atlanta Thrashers in
2000–01.
</item 79>

<item 80>
Gerry Morielli
In 1978, Morielli signed with the Houston Hurricane of the North American Soccer League. He would play three seasons with the Hurricane. In the fall of 1978, he
began his indoor career with the Houston Summit of the Major Indoor Soccer League. The Summit drew most of its roster from the Hurricane. After two seasons with
the Summit, Morielli moved to the Baltimore Blast for one season before finishing his career with the Hartford Hellions.
</item 80>

<item 81>
Winston Foster
Born in South Yardley, Birmingham, Foster joined Birmingham City as a junior, making his first team debut at the age of 19 as a full back. For the next three
seasons he played occasionally for the first team either at full back or as Trevor Smith's deputy at centre-half, most notably in the first leg of the 1961
Inter-Cities Fairs Cup Final against A.S. Roma. When Smith sustained the injury that resulted in him leaving the club, Foster took over at centre half and kept
his place for another couple of seasons. He was used less frequently in his last two years at the club, and spent three months on loan at Crewe Alexandra before
making a permanent move to Plymouth Argyle where he ended his Football League career. He went on to play for Chelmsford City and Bromsgrove Rovers, and spent
one season as Bromsgrove's assistant manager.
</item 81>

<item 82>
List of first overall WNBA draft picks
The Women's National Basketball Association's first overall pick is the player who is selected first among all eligible draftees by a team during the annual
Women's National Basketball Association (WNBA) Draft. The first pick is awarded to the team that wins the WNBA draft lottery; in most cases, that team had a
losing record in the previous season.
</item 82>

<item 83>
Frank Campos
Born in Havana, Campos played in organized baseball for nine seasons (1944–1945; 1948–1954). He made his debut with Washington after winning the 1951 batting
championship of the Class B Tri-State League, batting .368 with 177 hits. In his debut game for the Senators on September 11, 1951, Campos doubled in his first
MLB at bat off Howie Judson of the Chicago White Sox. He continued his hot streak by racking up four multi-hit games in his next seven Major League appearances,
and batted .423 with 11 hits in 26 at bats during his September trial.
</item 83>

<item 84>
Bottom of the 9th '99
Baltimore Orioles center fielder Brady Anderson is featured on the cover. "Bottom of the 9th '99" does not have a Major League Baseball license, but it is
endorsed by the Major League Baseball Players Association. This game has the 1998 opening day rosters with over 700 players. This game has six playing modes:
exhibition, season, training, trade, statistics, and scenario mode.
</item 84>

<item 85>
Don Werner
Donald Paul Werner (born March 8, 1953 in Appleton, Wisconsin) is a retired Major League Baseball catcher. He played during seven seasons at the major league
level, playing for the Cincinnati Reds and Texas Rangers (baseball). In 1978, the Reds starting catcher, Johnny Bench, sat out 20 plus games with an injury
which gave Don a starting role. On June 16 of the same year he caught the only no-hitter of Hall of Famer Tom Seaver's career. He was drafted by the Reds in the
5th round of the amateur draft. Werner played his first professional season with their Rookie League Gulf Coast Reds in 1971, and his last with Texas' Triple-A
club, the Oklahoma RedHawks in .
</item 85>

<item 86>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 86>

<item 87>
Mike Trout
He started his professional career in 2009 playing for the Arizona Angels of the rookie - level Arizona League, hitting. 360 with a. 418 OBP and. 506 SLG with
one home run, 25 runs batted in (RBIs), and 13 stolen bases in 187 plate appearances over 39 games. He was beaten out in being named AZL Most Valuable Player by
Cody Decker. He finished the season playing for the Cedar Rapids Kernels of the Class A Midwest League, hitting. 267 over 20 plate appearances in five games.
</item 87>

<item 88>
Billy Williams
Billy Williams Williams in 2013 Left fielder Born: (1938 - 06 - 15) June 15, 1938 (age 80) Whistler, Alabama Batted: Left Threw: Right MLB debut August 6, 1959,
for the Chicago Cubs Last MLB appearance October 2, 1976, for the Oakland Athletics MLB statistics Batting average. 290 Hits 2,711 Home runs 426 Runs batted in
1,475 Teams Chicago Cubs (1959 -- 1974) Oakland Athletics (1975 -- 1976) Career highlights and awards 6 × All - Star (19622, 1964, 1965, 1968, 1972, 1973) NL
Rookie of the Year (1961) NL batting champion (1972) Chicago Cubs # 26 retired Member of the National Baseball Hall of Fame Induction Vote 85.71% (sixth ballot)
</item 88>

<item 89>
Clint Richardson
Clint Richardson Jr. (born August 7, 1956) is an American former professional basketball player who was selected by the Philadelphia 76ers in the 2nd round
(36th overall) of the 1979 NBA draft. A 6'3" guard from Seattle University, Richardson played in nine NBA seasons, from 1980 to 1989, with the 76ers and the
Indiana Pacers. He also played for one season (European Cup matches only) for one of the top Greek teams, AEK Athens, as well as a season in Italy. During his
NBA career, Richardson played in 586 games and scored a total of 4,084 points. His best year as a professional came during the 1985-86 season as a member of the
Pacers, appearing in 82 games and averaging 9.7 ppg. Richardson was a member of the team.
</item 89>

<item 90>
Jon Hand
Jon Thomas Hand (born November 13, 1963) is a former professional American football player who was selected by the Indianapolis Colts in the 1st round (4th
overall) of the 1986 NFL Draft. A 6' 6", . defensive end from the University of Alabama, Hand played in nine NFL seasons, all with the Colts. During his playing
days in Indianapolis, he started 110 of 121 career games. Was named to Pro Football Weekly's All-Rookie Team and led the team in sacks three times in 1988,
1989, and 1991. In 1989 Jon was 7th in the AFC in sacks with 10 and in 1988 he led his team with 5 sacks.
</item 90>

<item 91>
Tim Sherrill
Tim Sherrill (born September 10, 1965) is a former Major League Baseball (MLB) left-handed relief pitcher who played in 18 games for the St. Louis Cardinals
from 1990–1991.
</item 91>

<item 92>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 92>

<item 93>
Dorian Smith
Undrafted after two years at Oregon State University, Smith spent three weeks on the Winnipeg Blue Bombers' practice roster in 2008. On February 27, 2009, Smith
signed as a free agent with the Blue Bombers and played 36 games for the blue and gold. He recorded 8 sacks in his rookie season in 2009 and was the Bombers in
2010 when they led the CFL in sacks.
</item 93>

<item 94>
Arena Football League
Jim Foster, a promotions manager with the National Football League, conceived of indoor football while watching an indoor soccer match at Madison Square Garden
in 1981. While at the game, he wrote his idea on a 9x12 envelope, with sketches of the field and notes on gameplay. He presented the idea to a few friends at
the NFL offices, where he received praise and encouragement for his concept. After solidifying the rules and a business plan, and supplemented with sketches by
a professional artist, Foster presented his idea to various television networks. He reached an agreement with NBC for a "test game".
</item 94>

<item 95>
Stan Pawloski
Stanley Walter Pawloski (born September 6, 1931 in Wanamie, Pennsylvania) is an American former Major League Baseball second baseman who played in two games for
the Cleveland Indians during the 1955 season. Pawloski threw and batted right-handed, stood tall and weighed .
</item 95>

<item 96>
Will Sherman
Will Sherman (October 20, 1927 – October 11, 1997) was an American football defensive back who played with the National Football League's Los Angeles Rams from
1954 to 1960.
</item 96>

<item 97>
Branch Rickey
Wesley Branch Rickey (December 20, 1881 -- December 9, 1965) was an American sports executive. He was perhaps best known for breaking Major League Baseball's
color barrier by signing African American player Jackie Robinson, for drafting the first Hispanic superstar, Roberto Clemente, for creating the framework for
the modern minor league farm system, for encouraging the Major Leagues to add new teams through his involvement in the proposed Continental League, and for
introducing the batting helmet. He was elected to the Baseball Hall of Fame in 1967.
</item 97>

<item 98>
Nolan Pratt
Nolan Pratt was selected in the 5th round, 115th overall, in the 1993 NHL Entry Draft by the Hartford Whalers from the Portland Winter Hawks of the Western
Hockey League. Pratt made his NHL debut in the 1996–97 season with the Hartford Whalers, in the last year of the franchise. Pratt would then move with the team
to the Carolina Hurricanes.
</item 98>

<item 99>
Yao Ming
Yao was pressured to enter the NBA draft in 1999 by Li Yaomin, the deputy general manager of the Shanghai Sharks. Li also influenced Yao to sign a contract for
Evergreen Sports Inc. to serve as his agent. The agreement entitled Evergreen to 33% of Yao's earnings, but the contract was later determined to be invalid.When
Yao decided to enter the 2002 NBA draft, a group of advisers was formed that came to be known as "Team Yao". The team consisted of Yao's negotiator, Erik Zhang;
his NBA agent, Bill Duffy; his Chinese agent, Lu Hao; University of Chicago economics professor John Huizinga; and the vice president for marketing at BDA
Sports Management, Bill Sanders. Yao was widely predicted to be picked number one overall. However, some teams were concerned about Yao's NBA eligibility
because of uncertainty over whether the CBA would let Yao play in the United States.Shortly after Wang Zhizhi refused to return to China to play for the
national team and was subsequently banned from playing for China, the CBA stipulated that Yao would have to return to play for the national team.
</item 99>

<item 100>
2017 NHL Entry Draft
The New Jersey Devils, Philadelphia Flyers, and Dallas Stars won the draft lotteries that took place on April 29, 2017, giving them the first, second and third
picks overall. New Jersey moved up four spots to earn the first selection, while Philadelphia and Dallas moved up from the thirteenth and eighth spots,
respectively. In the process, the Colorado Avalanche, Vancouver Canucks, Vegas Golden Knights, and Arizona Coyotes were each knocked down three places from
first, second, third and fourth overall, respectively, while the Buffalo Sabres and Detroit Red Wings dropped two spots and the Florida Panthers, Los Angeles
Kings, Carolina Hurricanes, and Winnipeg Jets each dropped one place.
</item 100>
=== END ITEM id=f1eb3677ddbaf1b8 ===
