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

=== ITEM id=62f9c22bc5715c20 ===
Gold sentences and facts:
Sentence 0: With NBA scoring champion Kevin Durant, second-year point guard Russell Westbrook, and forward Jeff Green leading the way, the Thunder made the playoffs as the youngest team in the NBA with the 28th highest total salary in the league. The team became the youngest NBA playoff team (23.19, using data going back to 1952) based on average age weighted by minutes played. The Thunder were then eliminated by the eventual NBA champions, the Los Angeles Lakers in six games in the First Round. The 2009-10 Oklahoma City Thunder and the 2007-08 Denver Nuggets are tied at 50-32 for having the best 8th seed record in NBA history.
  Fact 0.0: With NBA scoring champion Kevin Durant, second-year point guard Russell Westbrook, and forward Jeff Green leading the way, the Thunder made the playoffs.
  Fact 0.1: The Thunder made the playoffs as the youngest team in the NBA.
  Fact 0.2: The Thunder made the playoffs with the 28th highest total salary in the league.
  Fact 0.3: The Thunder became the youngest NBA playoff team (23.19, using data going back to 1952) based on average age weighted by minutes played.
  Fact 0.4: The Thunder were eliminated by the eventual NBA champions, the Los Angeles Lakers, in six games in the First Round.
  Fact 0.5: The 2009-10 Oklahoma City Thunder and the 2007-08 Denver Nuggets are tied at 50-32 for having the best 8th seed record in NBA history.
Sentence 1: Wilt Chamberlain holds the all - time records for total points scored (4,029) and points per game (50.4) in a season; both records were achieved in the 1961 -- 62 season. He also holds the rookie records for points per game when he averaged 37.6 points in the 1959 -- 60 season. Among active players, Kevin Durant has the highest point total (2,593) and the highest scoring average (32.0) in a season; both were achieved in the 2013 -- 14 season.
  Fact 1.0: Wilt Chamberlain holds the all-time record for total points scored in a season (4,029).
  Fact 1.1: Wilt Chamberlain holds the all-time record for points per game in a season (50.4).
  Fact 1.2: Both of Wilt Chamberlain's all-time season records were achieved in the 1961-62 season.
  Fact 1.3: Wilt Chamberlain holds the rookie record for points per game, averaging 37.6 points in the 1959-60 season.
  Fact 1.4: Among active players, Kevin Durant has the highest point total in a season (2,593).
  Fact 1.5: Among active players, Kevin Durant has the highest scoring average in a season (32.0).
  Fact 1.6: Both of Kevin Durant's season records were achieved in the 2013-14 season.

Retrieved items:
<item 1>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 1>

<item 2>
Kobe Bryant
With career averages of 25.0 points, 5.2 rebounds, 4.7 assists, and 1.4 steals per game, he is considered one of the most complete players in NBA history. He
was the first player in NBA history to have at least 30,000 career points and 6,000 career assists, and is one of only four players with 25,000 points, 6,000
rebounds and 6,000 assists. Bryant led the NBA in scoring during the 2005 -- 06 and 2006 -- 07 seasons. His 81 - point performance against Toronto in 2006 was
the second - highest in NBA history, behind only Chamberlain's 100. He has scored at least 50 points 24 times in his career, which is third in league history
behind Jordan (31) and Chamberlain (118); six times Bryant scored at least 60. He was just the third player in NBA history to average 40 points in a calendar
month, which he has accomplished four times.
</item 2>

<item 3>
Kevin Durant
Virginia) Montrose Christian School (Rockville, Maryland) College Texas (2006 -- 2007) NBA draft 2007 / Round: 1 / Pick: 2nd overall Selected by the Seattle
SuperSonics Playing career 2007 -- present Career history 2007 -- 2016 Seattle SuperSonics / Oklahoma City Thunder 2016 -- present Golden State Warriors Career
highlights and awards NBA champion (2017) NBA Finals MVP (2017) NBA Most Valuable Player (2014) 9 × NBA All - Star (2010 -- 2018) NBA All - Star Game MVP (2012)
5 × All - NBA First Team (2010 -- 2014) 2 × All - NBA Second Team (2016, 2017) 4 × NBA scoring champion (2010 -- 2012, 2014) NBA Rookie of the Year (2008) NBA
Rookie Challenge MVP (2009) 50 -- 40 -- 90 club (2013) Consensus National College Player of the Year (2007) Consensus first - team All - American (2007) Big 12
Player of the Year (2007) No.
</item 3>

<item 4>
Kobe Bryant
Bryant was voted the league MVP in 2008 and led his team to the 2008 NBA Finals as the first seed in the Western Conference. In the 2008 Summer Olympics, he won
a gold medal as a member of the U.S. men's basketball team, occasionally referred to as ``The Redeem Team ''. He won another gold medal at the 2012 Summer
Olympics. He led the Lakers to two more championships in 2009 and 2010, winning the Finals MVP award on both occasions.
</item 4>

<item 5>
List of National Basketball Association annual scoring leaders
At 21 years and 197 days, Durant is the youngest scoring leader in NBA history, averaging 30.1 points in the 2009 -- 10 season. Russell Westbrook led the league
with an average of 31.6 points in the 2016 -- 17 season, when he also became the second NBA player to average a triple - double in a season. The most recent
champion is James Harden.
</item 5>

<item 6>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Top seed Houston Rockets Top scorer James Harden (Houston) Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 6>

<item 7>
Kobe Bryant
Kobe Bean Bryant (born August 23, 1978) is an American retired professional basketball player and businessman. He played his entire 20 - year career with the
Los Angeles Lakers of the National Basketball Association (NBA). He entered the NBA directly from high school and won five NBA championships with the Lakers.
Bryant is an 18 - time All - Star, 15 - time member of the All - NBA Team, and 12 - time member of the All - Defensive team. He led the NBA in scoring during
two seasons, and ranks third on the league's all - time regular season scoring and fourth on the all - time postseason scoring list. He holds the NBA record for
the most seasons playing with one franchise for an entire career, and is widely regarded as one of the greatest basketball players of all time. Bryant is the
first guard in NBA history to play for at least 20 seasons.
</item 7>

<item 8>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 8>

<item 9>
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Los Angeles Lakers Position Small forward / Guard League NBA (1984 - 12 - 30) December 30, 1984 (age 33)
Akron, Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron,
Ohio) NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland
Cavaliers 2010 -- 2014 Miami Heat 2014 -- 2018 Cleveland Cavaliers 2018 -- present Los Angeles Lakers Career highlights and awards 3 × NBA champion (2012, 2013,
2016) 3 × NBA Finals MVP (2012, 2013, 2016) 4 × NBA Most Valuable Player (2009, 2010, 2012,
</item 9>

<item 10>
LeBron James
LeBron Raymone James Sr. (/ ləˈbrɒn /; born December 30, 1984) is an American professional basketball player for the Los Angeles Lakers of the National
Basketball Association (NBA). Often considered the best basketball player in the world and regarded by some as the greatest player of all time, James' NBA
accomplishments are extensive and include four NBA Most Valuable Player Awards, three NBA Finals MVP Awards, two Olympic gold medals, three All - Star Game MVP
awards, and an NBA scoring title. He is the all - time NBA playoffs scoring leader and has amassed fourteen NBA All - Star Game appearances, twelve All - NBA
First Team designations, and five All - Defensive First Team honors.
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
LeBron James
LeBron James James with the Cavaliers in 2017 No. 23 -- Cleveland Cavaliers Position Small forward League NBA (1984 - 12 - 30) December 30, 1984 (age 33) Akron,
Ohio Nationality American Listed height 6 ft 8 in (2.03 m) Listed weight 250 lb (113 kg) Career information High school St. Vincent -- St. Mary (Akron, Ohio)
NBA draft 2003 / Round: 1 / Pick: 1st overall Selected by the Cleveland Cavaliers Playing career 2003 -- present Career history 2003 -- 2010 Cleveland Cavaliers
2010 -- 2014 Miami Heat 2014 -- present Cleveland Cavaliers Career highlights and awards 3 × NBA champion (2012, 2013, 2016) 3 × NBA Finals MVP (2012, 2013,
2016) 4 × NBA Most Valuable Player (2009, 2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008,
</item 12>

<item 13>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosted a game against the
Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played on February
18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14, 2018.
</item 13>

<item 14>
Kobe Bryant
5 × NBA champion (2000 -- 2002, 2009, 2010) 2 × NBA Finals MVP (2009, 2010) NBA Most Valuable Player (2008) 18 × NBA All - Star (1998, 2000 -- 2016) 4 × NBA All
- Star Game MVP (2002, 2007, 2009, 2011) 11 × All - NBA First Team (2002 -- 2004, 2006 -- 2013) 2 × All - NBA Second Team (2000, 2001) 2 × All - NBA Third Team
(1999, 2005) 9 × NBA All - Defensive First Team (2000, 2003, 2004, 2006 -- 2011) 3 × NBA All - Defensive Second Team (2001, 2002, 2012) 2 × NBA scoring champion
(2006, 2007) NBA Slam Dunk Contest champion (1997) NBA All - Rookie Second Team (1997) Naismith Prep Player of the Year (1996)
</item 14>

<item 15>
2017–18 NBA season
The 2017 -- 18 NBA season will be the 72nd season of the National Basketball Association (NBA). The regular season will begin on October 17, 2017, earlier than
previous seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosting a game
against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played
on February 18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14,
2018.
</item 15>

<item 16>
List of National Basketball Association annual scoring leaders
Wilt Chamberlain holds the all - time records for total points scored (4,029) and points per game (50.4) in a season; both records were achieved in the 1961 --
62 season. He also holds the rookie records for points per game when he averaged 37.6 points in the 1959 -- 60 season. Among active players, Kevin Durant has
the highest point total (2,593) and the highest scoring average (32.0) in a season; both were achieved in the 2013 -- 14 season.
</item 16>

<item 17>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 17>

<item 18>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 18>

<item 19>
List of highest-scoring NBA games
The highest - scoring regular season game is the triple - overtime game between the Detroit Pistons and the Denver Nuggets on December 13, 1983. The two teams
combined to score 370 points, with the Pistons defeating the Nuggets 186 -- 184. An NBA - record four players scored over 40 points in the game, including the
Nuggets' Kiki Vandeweghe with a game - high 51. The two teams also set several other NBA records, including the most points scored by one team (186 points), the
most points scored by a losing team (184), the most field goals by two teams (142), most field goals by one team (74) and most assists by two teams (93).
</item 19>

<item 20>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 20>
=== END ITEM id=62f9c22bc5715c20 ===

=== ITEM id=69c1d0c4f1a00038 ===
Gold sentences and facts:
Sentence 0: Brian Thomas Moynihan (born October 19, 1959) is an American lawyer, businessman and the chairman and CEO of Bank of America. He joined the board of directors, following his promotion to president and CEO in 2010.
  Fact 0.0: Brian Thomas Moynihan (born October 19, 1959) is an American lawyer and businessman.
  Fact 0.1: Brian Thomas Moynihan is the chairman and CEO of Bank of America.
  Fact 0.2: Brian Thomas Moynihan joined the board of directors following his promotion to president and CEO in 2010.
Sentence 1: Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214 cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major cities.
  Fact 1.0: Boston is an intellectual, technological, and political center.
  Fact 1.1: Boston has lost some important regional institutions.
  Fact 1.2: Boston lost The Boston Globe through its acquisition by The New York Times.
  Fact 1.3: Boston lost local financial institutions such as FleetBoston Financial through mergers and acquisitions.
  Fact 1.4: FleetBoston Financial was acquired by Charlotte-based Bank of America in 2004.
  Fact 1.5: Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati-based Macy's.
  Fact 1.6: Boston has experienced gentrification in the latter half of the 20th century.
  Fact 1.7: Housing prices in Boston have increased sharply since the 1990s.
  Fact 1.8: Living expenses in Boston have risen.
  Fact 1.9: Boston has one of the highest costs of living in the United States.
  Fact 1.10: Boston was ranked the 129th most expensive major city in the world in a 2011 survey of 214 cities.
  Fact 1.11: Despite cost of living issues, Boston ranks high on livability ratings.
  Fact 1.12: Boston ranked 36th worldwide in quality of living in 2011 in a survey of 221 major cities.

Retrieved items:
<item 1>
Boston
Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe
by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by
Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston
has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and
Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214
cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major
cities.
</item 1>

<item 2>
Bank of America Home Loans
Bank of America Home Loans is the mortgage unit of Bank of America. In 2008, Bank of America purchased the failing Countrywide Financial for $4.1 billion. In
2006, Countrywide financed 20% of all mortgages in the United States, at a value of about 3.5% of United States GDP, a proportion greater than any other single
mortgage lender.
</item 2>

<item 3>
David A. Galloway
David A. Galloway (born 1943), a Canadian, was the CEO of Torstar and was chairman of the board of Bank of Montreal from 2004 to 2012, which is also known as
BMO Financial Group.
</item 3>

<item 4>
Brian Moynihan
Brian Thomas Moynihan (born October 19, 1959) is an American lawyer, businessman and the chairman and CEO of Bank of America. He joined the board of directors,
following his promotion to president and CEO in 2010.
</item 4>

<item 5>
RBC Bank
On June 19, 2011, PNC Financial Services agreed to buy RBC Bank USA from Royal Bank of Canada for $3.45 billion. The sale of RBC Bank closed in March 2012. Upon
acquisition, all RBC Bank branches were rebranded as PNC branches and the RBC Bank brand became dormant for US customers.
</item 5>

<item 6>
Ken Hachikian
He received his BA in Economics and MBA from Harvard University. As a financial and operating executive, he worked for 9 years with The Boston Consulting Group,
advising Fortune 1000 companies on corporate, financial and operational strategies. From 1991 to 1994, Hachikian served as President of LINC Scientific Leasing,
Inc., and, from 1983 to 1989, as President and CEO of Wellesley Medical Management, Inc. He is the Board Chairman of the Cambridge Heart, Inc.
</item 6>

<item 7>
Paul Saleh
Paul N. Saleh (born 1957), is an American business executive who served as the Chief Financial Officer (CFO) and Executive Vice President for Nextel
Communications. He later served as interim chief executive officer (CEO) of Sprint Nextel Corporation in late 2007 and as the company's CFO from 2001 to 2008.
In November, 2010 Mr. Saleh was named Gannett's Chief Financial Officer. In May, 2012 Mr. Saleh was named CSC's Chief Financial Officer and currently holds this
position.
</item 7>

<item 8>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 8>

<item 9>
John W. Henry
John William Henry II (born September 13, 1949) is an American businessman and investor and the founder of John W. Henry & Company, an investment management
firm. He is the principal owner of The Boston Globe, the Boston Red Sox and Liverpool Football Club and co-owner of Roush Fenway Racing. In March 2006, Boston
Magazine estimated Henry's net worth at $1.1 billion but noted that his company had recently experienced difficulties. In November 2012, the company announced
that it would stop managing clients' money by the end of the year, and Henry confirmed that total assets under the firm's management had fallen from $2.5
billion in 2006 to less than $100 million as of late 2012. As of July 2017, Forbes estimated his net worth to be $2.6 billion.
</item 9>

<item 10>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 10>
=== END ITEM id=69c1d0c4f1a00038 ===

=== ITEM id=0705acf9cf3efe19 ===
Gold sentences and facts:
Sentence 0: Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites, but were long unable to obtain reference values for the isotope ratios in the Sun, believed to be the same as those of the primordial solar nebula. Analysis of a silicon wafer exposed to the solar wind in space and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than does the Earth. The measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of dust grains that formed the Earth.
  Fact 0.0: Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites.
  Fact 0.1: Planetary geologists were long unable to obtain reference values for the isotope ratios in the Sun.
  Fact 0.2: The isotope ratios in the Sun are believed to be the same as those of the primordial solar nebula.
  Fact 0.3: Analysis of a silicon wafer exposed to the solar wind and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than the Earth.
  Fact 0.4: The measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of the dust grains that formed the Earth.
Sentence 1: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of scientific works of the Hellenistic Era.
  Fact 1.0: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System.
  Fact 1.1: Historically, Heliocentrism was opposed to geocentrism, which placed the Earth at the center.
  Fact 1.2: The notion that the Earth revolves around the Sun was proposed as early as the 3rd century BC by Aristarchus of Samos.
  Fact 1.3: At least in the medieval world, Aristarchus's Heliocentrism attracted little attention.
  Fact 1.4: Aristarchus's Heliocentrism possibly attracted little attention because of the loss of scientific works of the Hellenistic Era.

Retrieved items:
<item 1>
2997 Cabrera
It was discovered by the Felix Aguilar Observatory at Leoncito Astronomical Complex, Argentina, on 17 June 1974. It orbits the Sun in the central main-belt at a
distance of 2.0–3.1 AU once every 4 years and 1 month (1,492 days). Its orbit has an eccentricity of 0.20 and an inclination of 7° with respect to the ecliptic.
</item 1>

<item 2>
WASP-12
In 2008, the extrasolar planet WASP-12b was discovered orbiting WASP-12 by the transit method. Its high carbon-to-oxygen ratio indicates that rocky planets that
might have formed in the star system; it may be a carbon planet.
</item 2>

<item 3>
Nebular hypothesis
The nebular hypothesis is the most widely accepted model in the field of cosmogony to explain the formation and evolution of the Solar System (as well as other
planetary systems). It suggests that the Solar System formed from nebulous material. The theory was developed by Immanuel Kant and published in his Allgemeine
Naturgeschichte und Theorie des Himmels (``Universal Natural History and Theory of the Heavens ''), published in 1755. Originally applied to the Solar System,
the process of planetary system formation is now thought to be at work throughout the Universe. The widely accepted modern variant of the nebular hypothesis is
the solar nebular disk model (SNDM) or solar nebular model. It offered explanations for a variety of properties of the Solar System, including the nearly
circular and coplanar orbits of the planets, and their motion in the same direction as the Sun's rotation. Some elements of the original nebular hypothesis are
echoed in modern theories of planetary formation, but most elements have been superseded.
</item 3>

<item 4>
Heliocentrism
Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was
opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC
by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of
scientific works of the Hellenistic Era.
</item 4>

<item 5>
PSR J1719−1438
PSR J1719-1438 was discovered in 2011 by the High Time Resolution Survey, a radio astronomy search for astronomical objects that rapidly vary in radio
brightness, such as pulsars. Timing measurements using the Parkes Telescope and Lovell Telescope showed that it has a low-mass companion: PSR J1719-1438 b. The
companion has a mass similar to that of Jupiter, but 40% of the diameter. It orbits the pulsar with a period of 2 hours 10 minutes and 37 seconds, at a distance
of around 600,000 km (0.89 solar radii). The companion is likely the remnant of a star whose outer layers were siphoned off by the more massive pulsar.
Calculations show the companion has a minimum density of 23 grams per cubic centimeter and is probably an ultra-low-mass carbon–oxygen white dwarf.
</item 5>

<item 6>
Sun
The Sun is the star at the center of the Solar System. It is a nearly perfect sphere of hot plasma, with internal convective motion that generates a magnetic
field via a dynamo process. It is by far the most important source of energy for life on Earth. Its diameter is about 1.39 million kilometers, i.e. 109 times
that of Earth, and its mass is about 330,000 times that of Earth, accounting for about 99.86% of the total mass of the Solar System. About three quarters of the
Sun's mass consists of hydrogen (~ 73%); the rest is mostly helium (~ 25%), with much smaller quantities of heavier elements, including oxygen, carbon, neon,
and iron.
</item 6>

<item 7>
Hellenistic period
Astronomers like Hipparchus (c. 190 – c. 120 BC) built upon the measurements of the Babylonian astronomers before him, to measure the precession of the Earth.
Pliny reports that Hipparchus produced the first systematic star catalog after he observed a new star (it is uncertain whether this was a nova or a comet) and
wished to preserve astronomical record of the stars, so that other new stars could be discovered. It has recently been claimed that a celestial globe based on
Hipparchus's star catalog sits atop the broad shoulders of a large 2nd-century Roman statue known as the Farnese Atlas. Another astronomer, Aristarchos of Samos
developed a heliocentric system.
</item 7>

<item 8>
Jupiter
Jupiter has been called the Solar System's vacuum cleaner, because of its immense gravity well and location near the inner Solar System. It receives the most
frequent comet impacts of the Solar System's planets. It was thought that the planet served to partially shield the inner system from cometary bombardment.
However, recent computer simulations suggest that Jupiter does not cause a net decrease in the number of comets that pass through the inner Solar System, as its
gravity perturbs their orbits inward roughly as often as it accretes or ejects them. This topic remains controversial among scientists, as some think it draws
comets towards Earth from the Kuiper belt while others think that Jupiter protects Earth from the alleged Oort cloud. Jupiter experiences about 200 times more
asteroid and comet impacts than Earth.A 1997 survey of early astronomical records and drawings suggested that a certain dark surface feature discovered by
astronomer Giovanni Cassini in 1690 may have been an impact scar. The survey initially produced eight more candidate sites as potential impact observations that
he and others had recorded between 1664 and 1839. It was later determined, however, that these candidate sites had little or no possibility of being the results
of the proposed impacts.More recent discoveries include the following:
</item 8>

<item 9>
Oxygen
Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites, but were long unable to
obtain reference values for the isotope ratios in the Sun, believed to be the same as those of the primordial solar nebula. Analysis of a silicon wafer exposed
to the solar wind in space and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than does the Earth. The
measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of dust grains that
formed the Earth.
</item 9>

<item 10>
Charles T. Kowal
Charles Thomas Kowal (November 8, 1940 – November 28, 2011) was an American astronomer known for his observations and discoveries in the Solar System. As a
staff astronomer at Caltech's Mount Wilson and Palomar Mountain observatories between 1961 and 1984, he found the first of a new class of Solar System objects,
the centaurs, discovered two moons of the planet Jupiter, and discovered or co-discovered a number of asteroids, comets and supernovae. He was awarded the James
Craig Watson Medal for his contributions to astronomy in 1979.
</item 10>
=== END ITEM id=0705acf9cf3efe19 ===

=== ITEM id=755e62256c9c444f ===
Gold sentences and facts:
Sentence 0: BULLET::::- Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series "Smallville", portrayed by actor Ryan Kennedy. In the episode, Rokk is seen as the silent leader type. The most determined of the group, Rokk comes the closest to killing Chloe Sullivan, only to be stopped by Clark Kent, who informs Rokk that any Legion inspired by him should never resort to murder. When the group does defeat Brainiac by extracting him from Chloe - Rokk playing a crucial role as he magnetically extracts the particles of Brainiac from her body - Rokk changes the Legion rules accordingly. Just before he leaves, Rokk warns Clark of the days ahead, telling him to be careful. Though mainly referred to as Rokk, Lightning Lad calls him "Cos" at one point in the episode. He later returns in the season finale to give Clark a new Legion ring after his was destroyed in "Infamous" and warns him that nothing can stop Doomsday from killing him. He gives Clark the ring and tells him to send Doomsday to the future, as the Legion is prepared to fight him there.
  Fact 0.0: Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series "Smallville".
  Fact 0.1: Cosmic Boy (Rokk) was portrayed by actor Ryan Kennedy in Smallville.
  Fact 0.2: In the episode, Rokk is seen as the silent leader type.
  Fact 0.3: Rokk is the most determined of the group.
  Fact 0.4: Rokk comes the closest to killing Chloe Sullivan.
  Fact 0.5: Clark Kent stopped Rokk from killing Chloe Sullivan.
  Fact 0.6: Clark Kent informed Rokk that any Legion inspired by him should never resort to murder.
  Fact 0.7: The group defeats Brainiac by extracting him from Chloe.
  Fact 0.8: Rokk plays a crucial role in defeating Brainiac by magnetically extracting the particles of Brainiac from Chloe's body.
  Fact 0.9: Rokk changes the Legion rules accordingly.
  Fact 0.10: Just before he leaves, Rokk warns Clark of the days ahead and tells him to be careful.
  Fact 0.11: Lightning Lad calls Rokk "Cos" at one point in the episode.
  Fact 0.12: Rokk returns in the season finale to give Clark a new Legion ring.
  Fact 0.13: Clark's earlier Legion ring was destroyed in "Infamous".
  Fact 0.14: Rokk warns Clark that nothing can stop Doomsday from killing him.
  Fact 0.15: Rokk gives Clark the ring.
  Fact 0.16: Rokk tells Clark to send Doomsday to the future.
  Fact 0.17: The Legion is prepared to fight Doomsday in the future.
Sentence 1: Smallville is an American television series developed by writer-producers Alfred Gough and Miles Millar, based on the DC Comics character Superman created by Jerry Siegel and Joe Shuster. The series, initially broadcast by The WB, premiered on October 16, 2001. After "Smallville"s fifth season, The WB and UPN merged to form The CW, the series' later United States broadcaster. "Smallville", which ended its tenth and final season on May 13, 2011, follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman. The first four seasons focus on Clark and his friends in high school. After season five "Smallville" ventures into adult settings, eventually focusing on his career at the "Daily Planet" and introducing other DC comic-book superheroes and villains.
  Fact 1.0: Smallville is an American television series.
  Fact 1.1: Smallville was developed by writer-producers Alfred Gough and Miles Millar.
  Fact 1.2: Smallville is based on the DC Comics character Superman.
  Fact 1.3: Superman was created by Jerry Siegel and Joe Shuster.
  Fact 1.4: Smallville was initially broadcast by The WB.
  Fact 1.5: Smallville premiered on October 16, 2001.
  Fact 1.6: After Smallville's fifth season, The WB and UPN merged to form The CW.
  Fact 1.7: The CW is the series' later United States broadcaster.
  Fact 1.8: Smallville ended its tenth and final season on May 13, 2011.
  Fact 1.9: Smallville follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman.
  Fact 1.10: The first four seasons focus on Clark and his friends in high school.
  Fact 1.11: After season five, Smallville ventures into adult settings.
  Fact 1.12: After season five, Smallville eventually focuses on Clark's career at the Daily Planet.
  Fact 1.13: After season five, Smallville introduces other DC comic-book superheroes and villains.

Retrieved items:
<item 1>
Cosmic Boy
BULLET::::- Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series
"Smallville", portrayed by actor Ryan Kennedy. In the episode, Rokk is seen as the silent leader type. The most determined of the group, Rokk comes the closest
to killing Chloe Sullivan, only to be stopped by Clark Kent, who informs Rokk that any Legion inspired by him should never resort to murder. When the group does
defeat Brainiac by extracting him from Chloe - Rokk playing a crucial role as he magnetically extracts the particles of Brainiac from her body - Rokk changes
the Legion rules accordingly. Just before he leaves, Rokk warns Clark of the days ahead, telling him to be careful. Though mainly referred to as Rokk, Lightning
Lad calls him "Cos" at one point in the episode. He later returns in the season finale to give Clark a new Legion ring after his was destroyed in "Infamous" and
warns him that nothing can stop Doomsday from killing him. He gives Clark the ring and tells him to send Doomsday to the future, as the Legion is prepared to
fight him there.
</item 1>

<item 2>
Marvel Comics
Marvel counts among its characters such well-known superheroes as Spider-Man, Iron Man, Captain America, Wolverine, Thor, Hulk, Ant-Man, such teams as the
Avengers, the Guardians of the Galaxy, the Fantastic Four, the Inhumans and the X-Men, and antagonists such as Doctor Doom, The Enchantress, Green Goblin,
Ultron, Doctor Octopus, Thanos, Magneto and Loki. Most of Marvel's fictional characters operate in a single reality known as the Marvel Universe, with locations
that mirror real-life cities. Characters such as Spider-Man, the Fantastic Four, the Avengers, Daredevil and Doctor Strange are based in New York City, whereas
the X-Men have historically been based in Salem Center, New York and Hulk's stories often have been set in the American Southwest.
</item 2>

<item 3>
The Maxx
The Maxx is an American comic book series created by Sam Kieth in 1993 and originally published monthly by Image Comics, then collected in trade paperback by DC
Comic's Wildstorm imprint. Starting in November 2013, it has been republished by IDW with new colors and improved scans of the original artwork by Sam Kieth and
Jim Sinclair. The comic book, starring an eponymous purple hero, spawned an animated series on MTV. The first appearance of The Maxx was in "Primer" #5,
published by .
</item 3>

<item 4>
Mark Schultz (comics)
Mark Schultz (; born June 7, 1955) is an American writer and illustrator of books and comics. His most widely recognized work is his self-created and owned
comic book series, "Xenozoic Tales," about a post-apocalyptic world where dinosaurs and other prehistoric creatures coexist with humans. He is also the current
writer of the "Prince Valiant" comic strip.
</item 4>

<item 5>
Ultimate Adventures
Ultimate Adventures was a six-issue comic book, written by Ron Zimmerman and drawn by Duncan Fegredo, and published by Marvel Comics. It starred Hawk-Owl and
Woody, two characters who were purposefully designed as blatant parodies of Batman and Robin. At the time of its publication, it was the only Ultimate title to
introduce characters who were not explicitly based on pre-existing Marvel characters. ("Ultimate Spider-Man" followed suit with Geldoff and the series "Ultimate
X-Men" has since added the characters of Syndicate and Magician.)
</item 5>

<item 6>
Superman
Superman debuted as the cover feature of the anthology Action Comics # 1 (cover - dated June 1938 and published on April 18, 1938). The series was an immediate
success, and reader feedback showed it was because of the Superman character. In June 1939, Detective Comics began a sister series, Superman, dedicated
exclusively to the character. Action Comics eventually became dedicated to Superman stories too, and both it and Superman have been published without
interruption since 1938 (ignoring changes to the titles and numbering). A large number of other series and miniseries have been published as well. Superman has
also appeared as a regular or semi-regular character in a number of superhero team series, such as Justice League of America and World's Finest Comics, and in
spin - off series such as Supergirl. Sales of Action Comics and Superman declined steadily from the 1950s, but rose again starting in 1987. Superman # 75 (Nov
1992) sold over 6 million copies, making it the best - selling issue of a comic book of all time, thanks to a media sensation over the possibly permanent death
of the character in that issue.
</item 6>

<item 7>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with Iron Man # 1 (May 1968). The series' indicia gives its copyright title Iron
Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the character with
Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox, and Thanos in
issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel Comics writers
and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 7>

<item 8>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with The Invincible Iron Man # 1 (May 1968). The series' indicia gives its copyright
title Iron Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the
character with Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox,
and Thanos in issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel
Comics writers and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 8>

<item 9>
Marvel Comics
While no other Timely character would achieve the success of these "big three", some notable heroes—many of which continue to appear in modern-day retcon
appearances and flashbacks—include the Whizzer, Miss America, the Destroyer, the original Vision, and the Angel. Timely also published one of humor cartoonist
Basil Wolverton's best-known features, "Powerhouse Pepper", as well as a line of children's funny-animal comics featuring popular characters like Super Rabbit
and the duo Ziggy Pig and Silly Seal.
</item 9>

<item 10>
L.E.G.I.O.N.
L.E.G.I.O.N. is a science fiction comic book created by Keith Giffen, Bill Mantlo and Todd McFarlane and published by DC Comics. The principal subject of the
comic book is a team of fictional extraterrestrial superheroes. The characters first appeared in "Invasion!" #1 (December 1988). The original series chronicled
the formation and activity of an interplanetary police force whose mission was to act as a peace-keeping force in their galaxy.
</item 10>

<item 11>
Juggernaut (comics)
Juggernaut (Cain Marko) is a fictional character appearing in American comic books published by Marvel Comics. The character, who first appeared in "X-Men" #12
(July 1965), was created by writer Stan Lee and artist/co-writer Jack Kirby. He is the stepbrother of Professor X.
</item 11>

<item 12>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 12>

<item 13>
Batman (comic book)
Batman is an ongoing American comic book series featuring the DC Comics hero of the same name. The character first appeared in Detective Comics # 27 (cover
dated May 1939). Batman proved to be so popular that a self - titled ongoing comic book series began publication with a cover date of Spring 1940. It was first
advertised in early April 1940, one month after the first appearance of his new sidekick, Robin, the Boy Wonder.
</item 13>

<item 14>
The Crossovers
The Crossovers is a comic book series created in 2003 by Robert Rodi (writer), Mauricet (penciller #1-6) and Ernie Colón (inker), and published by CrossGen. The
comics are self-referential and multi-genre satire.
</item 14>

<item 15>
Nightcrawler (comics)
After hinting for many years that Mystique was indeed Nightcrawler's biological mother, it was confirmed by writer Scott Lobdell in X-Men Unlimited # 4. In
2003, it was revealed that although Mystique was married to a wealthy German, Herr Wagner, Nightcrawler's father was Azazel, a member of a race of demonic -
looking mutants known as the Neyaphem which date back to Biblical times that were banished to another dimension by a race of angelic mutants. The storyline was
furthered by the revelation that fellow X-Man Archangel's healing blood did not heal Nightcrawler, and in fact caused him great pain.
</item 15>

<item 16>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 16>

<item 17>
Boyd Kirkland
Boyd Douglas Kirkland (November 4, 1950 – January 27, 2011) was an American television director of animated cartoons. He was best known for his work on "X-Men
Evolution". His other famous works included "". He suffered from idiopathic pulmonary fibrosis (IPF) and interstitial lung disease (ILD). While in ICU at Ronald
Reagan UCLA Medical Center, he died waiting for a lung transplant on January 27, 2011. He has a book dedicated to him called Guardians of the Galaxy cosmic
team-up.
</item 17>

<item 18>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 18>

<item 19>
Damian Wayne
Having grown up in a laboratory, Damian Wayne as a pre-adolescent is left by his mother in the care of his father, who had been unaware of his son's existence.
He is violent and self - important and was trained by the League of Assassins, learning to kill at a young age, which troubles the relationship with his father,
who refuses to kill. However, the Dark Knight does care for his lost progeny. After the events of Batman R.I.P. and Batman: Battle for the Cowl, he takes the
role of Robin at ten years of age, becoming the fifth person to use the Robin persona. He first worked with Dick Grayson before going to work alongside his
father, upon the original's return to the role of Batman. He continued to serve as Robin until 2013's Batman, Inc. # 8, in which he is killed by the Heretic, an
agent of his mother and his own artificially - aged clone. In 2014's Batman and Robin vol. 2, # 37, Batman resurrects Damian Wayne.
</item 19>

<item 20>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 20>
=== END ITEM id=755e62256c9c444f ===

=== ITEM id=755514bad211d7e1 ===
Gold sentences and facts:
Sentence 0: The titular character Jason Bourne does not appear in The Bourne Legacy, because actor Matt Damon chose not to return for the fourth film, due to Paul Greengrass not directing. Bourne is shown in pictures and mentioned by name several times throughout the film. Tony Gilroy, co-screenwriter of the first three films, sought to continue the story of the film series without changing its key events, and parts of The Bourne Legacy take place at the same time as the previous film, The Bourne Ultimatum (2007).
  Fact 0.0: The titular character Jason Bourne does not appear in The Bourne Legacy.
  Fact 0.1: Actor Matt Damon chose not to return for the fourth film.
  Fact 0.2: Matt Damon chose not to return for the fourth film because Paul Greengrass was not directing.
  Fact 0.3: Bourne is shown in pictures in The Bourne Legacy.
  Fact 0.4: Bourne is mentioned by name several times throughout The Bourne Legacy.
  Fact 0.5: Tony Gilroy is the co-screenwriter of the first three films of the Bourne series.
  Fact 0.6: Tony Gilroy sought to continue the story of the film series without changing its key events.
  Fact 0.7: Parts of The Bourne Legacy take place at the same time as the previous film, The Bourne Ultimatum (2007).
Sentence 1: The Bourne Betrayal is the title for the novel by Eric Van Lustbader and the fifth novel in the Jason Bourne series created by Robert Ludlum. It was published in June 2007. It is Lustbader's second Bourne novel, following "The Bourne Legacy" that was published in 2004. Lustbader has written a sequel to "The Bourne Betrayal" titled "The Bourne Sanction".
  Fact 1.0: The Bourne Betrayal is the title of the novel by Eric Van Lustbader.
  Fact 1.1: The Bourne Betrayal is the fifth novel in the Jason Bourne series created by Robert Ludlum.
  Fact 1.2: The Bourne Betrayal was published in June 2007.
  Fact 1.3: The Bourne Betrayal is Lustbader's second Bourne novel.
  Fact 1.4: Lustbader's first Bourne novel was The Bourne Legacy, published in 2004.
  Fact 1.5: Lustbader has written a sequel to The Bourne Betrayal titled The Bourne Sanction.

Retrieved items:
<item 1>
Bourne (film series)
Producer Frank Marshall said Universal Pictures is hoping to plan a sequel to Jason Bourne, making it the sixth Bourne film. He also stated that a sequel to The
Bourne Legacy featuring Renner's Cross is unlikely although he did not explicitly rule it out. However, in March 2017, Matt Damon cast doubt upon a sequel,
hinting that people ``might be done ''with the character.
</item 1>

<item 2>
The Bourne Betrayal
The Bourne Betrayal is the title for the novel by Eric Van Lustbader and the fifth novel in the Jason Bourne series created by Robert Ludlum. It was published
in June 2007. It is Lustbader's second Bourne novel, following "The Bourne Legacy" that was published in 2004. Lustbader has written a sequel to "The Bourne
Betrayal" titled "The Bourne Sanction".
</item 2>

<item 3>
The Bourne Ultimatum (film)
The Bourne Ultimatum is a 2007 action spy film directed by Paul Greengrass loosely based on the novel of the same name by Robert Ludlum.  The screenplay was
written by Tony Gilroy, Scott Z. Burns and George Nolfi and based on a screen story of the novel by Gilroy.  The Bourne Ultimatum is the third in the Jason
Bourne film series, being preceded by The Bourne Identity (2002) and The Bourne Supremacy (2004). The fourth film, The Bourne Legacy, was released in August
2012, without the involvement of Damon, and the fifth film (a direct sequel to Ultimatum), Jason Bourne, was released in July 2016.
</item 3>

<item 4>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the Jason
Bourne novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by The Bourne Identity (2002), The Bourne Supremacy (2004), and
The Bourne Ultimatum (2007). Although this film has the same title as Van Lustbader's first Bourne novel, The Bourne Legacy, the actual screenplay bears little
resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross (played by
Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 4>

<item 5>
The Bourne Legacy (film)
The titular character Jason Bourne does not appear in The Bourne Legacy, because actor Matt Damon chose not to return for the fourth film, due to Paul
Greengrass not directing. Bourne is shown in pictures and mentioned by name several times throughout the film. Tony Gilroy, co-screenwriter of the first three
films, sought to continue the story of the film series without changing its key events, and parts of The Bourne Legacy take place at the same time as the
previous film, The Bourne Ultimatum (2007).
</item 5>

<item 6>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the "Jason
Bourne" novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by "The Bourne Identity" (2002), "The Bourne Supremacy" (2004),
and "The Bourne Ultimatum" (2007). Although this film has the same title as Van Lustbader's first "Bourne" novel, "The Bourne Legacy", the actual screenplay
bears little resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross
(played by Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 6>

<item 7>
Graph query row:
work: The Bourne Betrayal
kind: novel
person: None
relationship: None
role: None
relationship_detail: None
fact: None
</item 7>

<item 8>
The Bourne Deception
The Bourne Deception is the title for the novel by Eric Van Lustbader and the seventh novel in the Jason Bourne series created by Robert Ludlum. It was released
on June 9, 2009. It is Lustbader's fourth Bourne novel, following "The Bourne Sanction," which was published in 2008.
</item 8>

<item 9>
The Bourne Sanction
The Bourne Sanction is the title for the novel by Eric Van Lustbader and the sixth novel in the Jason Bourne series created by Robert Ludlum. It was released on
July 29, 2008. It is Lustbader's third Bourne novel, following "The Bourne Betrayal" that was published in 2007.
</item 9>

<item 10>
Bourne (film series)
Film U.S. release date Director Screenwriter (s) Story by Producer (s) The Bourne Identity June 14, 2002 (2002 - 06 - 14) Doug Liman Tony Gilroy and William
Blake Herron Doug Liman, Patrick Crowley and Richard N. Gladstein The Bourne Supremacy July 23, 2004 (2004 - 07 - 23) Paul Greengrass Tony Gilroy Frank
Marshall, Patrick Crowley and Paul L. Sandberg The Bourne Ultimatum August 3, 2007 (2007 - 08 - 03) Tony Gilroy, Scott Z. Burns and George Nolfi Tony Gilroy The
Bourne Legacy August 10, 2012 (2012 - 08 - 10) Tony Gilroy Tony Gilroy and Dan Gilroy Frank Marshall, Patrick Crowley, Jeffrey M. Weiner and Ben Smith Jason
Bourne July 29, 2016 (2016 - 07 - 29) Paul Greengrass Paul Greengrass and Christopher Rouse Matt Damon, Paul Greengrass, Gregory Goodman, Frank Marshall,
Jeffrey M. Weiner and Ben Smith
</item 10>
=== END ITEM id=755514bad211d7e1 ===
