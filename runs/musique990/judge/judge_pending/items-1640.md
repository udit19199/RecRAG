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

This file has 3 items.

=== ITEM id=46249f74055d6294 ===
Gold sentences and facts:
Sentence 0: A referee may stop the match when they or official ring physician decides that a wrestler cannot safely continue the match. This may be decided if the wrestler cannot continue the match due to an injury. At the Great American Bash in 2008, Chris Jericho was declared the winner of a match against Shawn Michaels when Michaels could not defend himself due to excessive blood loss and impaired vision. At NXT TakeOver: Rival in 2015, the referee stopped the match when Sami Zayn could not defend himself due to an injury sustained against Kevin Owens for the NXT Championship.
  Fact 0.0: A referee may stop the match when they or the official ring physician decides that a wrestler cannot safely continue the match.
  Fact 0.1: A match may be stopped if the wrestler cannot continue the match due to an injury.
  Fact 0.2: At the Great American Bash in 2008, Chris Jericho was declared the winner of a match against Shawn Michaels.
  Fact 0.3: Chris Jericho was declared the winner because Michaels could not defend himself due to excessive blood loss and impaired vision.
  Fact 0.4: At NXT TakeOver: Rival in 2015, the referee stopped the match.
  Fact 0.5: The referee stopped the NXT TakeOver: Rival match because Sami Zayn could not defend himself due to an injury sustained against Kevin Owens.
  Fact 0.6: The NXT TakeOver: Rival match in 2015 was for the NXT Championship.
Sentence 1: Overall, there have been 78 different Intercontinental Champions. Chris Jericho holds the record for the most reigns with nine, The Honky Tonk Man holds the longest reign at 454 days. Only three other wrestlers -- Pedro Morales, Don Muraco, and Randy Savage -- have held the championship for a continuous reign of more than a year. The current champion is The Miz, who is in his seventh reign. He won the championship by defeating Dean Ambrose at Extreme Rules in Baltimore, Maryland on June 4, 2017.
  Fact 1.0: There have been 78 different Intercontinental Champions overall.
  Fact 1.1: Chris Jericho holds the record for the most Intercontinental Championship reigns, with nine.
  Fact 1.2: The Honky Tonk Man holds the longest Intercontinental Championship reign, at 454 days.
  Fact 1.3: Only three other wrestlers, Pedro Morales, Don Muraco, and Randy Savage, have held the championship for a continuous reign of more than a year.
  Fact 1.4: The current Intercontinental Champion is The Miz.
  Fact 1.5: The Miz is in his seventh reign.
  Fact 1.6: The Miz won the championship by defeating Dean Ambrose at Extreme Rules in Baltimore, Maryland.
  Fact 1.7: The Miz won the championship on June 4, 2017.

Retrieved items:
<item 1>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26 wins. The second - longest winning streak is 22 by the 2017
Cleveland Indians, which is still ongoing and the American League record. The Chicago Cubs franchise has won 21 games twice, once in 1880 when they were the
Chicago White Stockings and once in 1935.
</item 1>

<item 2>
List of WWE Champions
The championship is generally contested in professional wrestling matches, in which participants execute scripted finishes rather than contend in direct
competition. Some reigns were held by champions using a ring name, while others use their real name. The first champion was Buddy Rogers, who won the
championship in 1963. The champion with the single longest reign is Bruno Sammartino with a reign of 2,803 days, while the record for longest combined reign is
also held by Sammartino at 4,040. The current champion is AJ Styles, who is in his second reign. He won the championship by defeating Jinder Mahal on SmackDown
in Manchester, England on November 7, 2017.
</item 2>

<item 3>
1980 Wimbledon Championships – Men's singles final
The 1980 Wimbledon Men's Singles final was the championship tennis match of the Men's Singles tournament at the 1980 Wimbledon Championships. In the final,
Björn Borg defeated John McEnroe 1 -- 6, 7 -- 5, 6 -- 3, 6 -- 7, 8 -- 6 to win the match. It was regarded at the time as the greatest match ever played. It
would be another 28 years before the 2008 Wimbledon men's singles final between Roger Federer and Rafael Nadal would rival the match as the greatest ever
played.
</item 3>

<item 4>
Super Bowl XXXII
Super Bowl XXXII was an American football game played between the National Football Conference (NFC) champion Green Bay Packers (who were defending their Super
Bowl XXXI championship) and the American Football Conference (AFC) champion Denver Broncos to decide the National Football League (NFL) champion for the 1997
season. The Broncos defeated the Packers by the score of 31–24. The game was played on January 25, 1998 at Qualcomm Stadium in San Diego, California, the second
time that the Super Bowl was held in that city. Super Bowl XXXII also made Qualcomm Stadium the only stadium in history to have the Super Bowl and the World
Series in the same year.
</item 4>

<item 5>
List of WWE Women's Champions
The Fabulous Moolah's first reign is the longest reign, and is officially recognized to be 10,170 days, due to WWE not recognizing title changes between 1956
and 1984 (her first reign's real number is 3,651 days, which is still the longest reign). Moolah technically also has the most reigns at 8, but since the WWE
does not recognize the title changes between 1956 and 1984, Moolah only has 4 reigns and Trish Stratus has the most reigns with 7. Mickie James has the shortest
reign with 1 hour. Wendi Richter is the youngest champion at the age of 22 years and 10 months, and Moolah is the oldest at the age of 76 years and 106 days.
Bertha Faye is the heaviest champion and The Kat is the lightest champion. Chyna is the only undefeated champion. The final champion was Layla, in her first and
only reign.
</item 5>

<item 6>
2008 Japanese motorcycle Grand Prix
The 2008 Japanese motorcycle Grand Prix was the fifteenth round of the 2008 MotoGP Championship. It took place on the weekend of 26–28 September 2008 at the
Twin Ring Motegi, located in Motegi, Japan.
</item 6>

<item 7>
2008 European Fencing Championships
The 2008 European Fencing Championships were held in Kiev, Ukraine. The event took place from July 5 to July 10, 2008.
</item 7>

<item 8>
Barry Bonds
298 Home runs 762 Hits 2,935 Runs batted in 1,996 Stolen bases 514 Teams Pittsburgh Pirates (1986 -- 1992) San Francisco Giants (1993 -- 2007) Career highlights
and awards 14 × All - Star (1990, 1992 -- 1998, 2000 -- 2004, 2007) 7 × NL MVP (1990, 1992, 1993, 2001 -- 2004) 8 × Gold Glove Award (1990 -- 1994, 1996 --
1998) 12 × Silver Slugger Award (1990 -- 1994, 1996, 1997, 2000 -- 2004) 3 × NL Hank Aaron Award (2001, 2002, 2004) 2 × NL batting champion (2002, 2004) 2 × NL
home run leader (1993, 2001) NL RBI leader (1993) MLB records 762 career home runs 73 home runs in a season 2,558 career walks 688 career intentional walks
</item 8>

<item 9>
List of oldest surviving professional wrestlers
Rank Name Sex Age Birth Notes Dory Funk Jr. 7004280100000000000 ♠ 76 years, 251 days February 3, 1941 Still wrestles in his own promotion Funking Conservatory
and various independent promotions in Japan. Great Kojika 7004275610000000000 ♠ 75 years, 167 days April 28, 1942 Still wrestles for Big Japan Pro Wrestling.
Bushwhacker Luke 7004258450000000000 ♠ 70 years, 277 days January 8, 1947 Wrestles independent shows as of 2017 Nikolai Volkoff 7004255660000000000 ♠ 69 years,
363 days October 14, 1947 Wrestled independent shows in the US and Canada as of June 2017. 5 Great Kabuki 7004252360000000000 ♠ 69 years, 34 days September 8,
1948 Most recent match took place on May 21, 2017, in Japan for All Japan Pro Wrestling.
</item 9>

<item 10>
2010 Sony Ericsson Open – Men's Singles
Andy Roddick beat Tomáš Berdych 7–5, 6–4 to win his first Masters 1000 event since 2006. It was his second title at the Sony Ericsson Open and his second title
of 2010.
</item 10>

<item 11>
NBA Defensive Player of the Year Award
Since its inception, the award has been given to 21 different players. Dikembe Mutombo and Ben Wallace have each won the award a record four times. Dwight
Howard is the only player to ever win the award in three consecutive seasons. Sidney Moncrief, Mark Eaton, Dennis Rodman, Hakeem Olajuwon, Alonzo Mourning, and
Kawhi Leonard have each won it twice. The most recent award recipient is Draymond Green of the Golden State Warriors.
</item 11>

<item 12>
Andy Roddick
In 2015, Roddick played for the Austin Aces in World Team Tennis. This was his eighth season in World Team Tennis and the fifth team for which he has played. He
was also the 2015 Champion of the QQQ Champions Series; a feat that he repeated again in 2017.
</item 12>

<item 13>
Bryan Bickell
Bryan Bickell (born March 9, 1986) is a Canadian retired professional ice hockey player who played for the Chicago Blackhawks and the Carolina Hurricanes of the
National Hockey League (NHL). He won the Stanley Cup with the Chicago Blackhawks in 2013 and 2015, and played in four early playoff games during the team's run
to the 2010 Stanley Cup championship. Bickell spent nearly 10 years with the Blackhawks organization before being traded to the Hurricanes before the season. He
was diagnosed with multiple sclerosis later that year and retired from playing hockey at the end of the season.
</item 13>

<item 14>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 14>

<item 15>
2002 World Series
The 2002 World Series was the championship series of Major League Baseball (MLB)'s 2002 season. The 98th edition of the World Series, it was a best - of - seven
playoff between the American League (AL) champion Anaheim Angels and the National League (NL) champion San Francisco Giants; the Angels defeated the Giants,
four games to three, to win their first World Series championship. The series was played from October 19 -- 27, 2002, at Pacific Bell Park in San Francisco and
Edison International Field of Anaheim in Anaheim.
</item 15>

<item 16>
1968 FIBA Intercontinental Cup
The 1968 FIBA Intercontinental Cup was the 3rd edition of the FIBA Intercontinental Cup for men's basketball clubs. It took place at Palestra and Spectrum,
Philadelphia. From the FIBA European Champions Cup participated Real Madrid and Simmenthal Milano, from the South American Club Championship participated
Botafogo, and from the NABL participated the Akron Wingfoots.
</item 16>

<item 17>
Cleveland Cavaliers
LeBron James returned to the Cavs in 2014 -- 15 and led the team back to the playoffs for the first time since 2010, where they claimed their second Eastern
Conference championship. The following season, Cleveland again won the Eastern Conference and returned to the NBA Finals, where they won their first NBA
championship and first major sports title in the city since 1964. The 2016 NBA Finals victory over the Golden State Warriors marked the first time in Finals
history a team had come back to win the series after trailing three games to one. Through the 2016 -- 17 season, the Cavs have made 21 playoff appearances, and
won six Central Division titles, four Eastern Conference titles, and one NBA title.
</item 17>

<item 18>
Professional wrestling
A referee may stop the match when they or official ring physician decides that a wrestler cannot safely continue the match. This may be decided if the wrestler
cannot continue the match due to an injury. At the Great American Bash in 2008, Chris Jericho was declared the winner of a match against Shawn Michaels when
Michaels could not defend himself due to excessive blood loss and impaired vision. At NXT TakeOver: Rival in 2015, the referee stopped the match when Sami Zayn
could not defend himself due to an injury sustained against Kevin Owens for the NXT Championship.
</item 18>

<item 19>
A.C. Milan
1968 -- 69, 1988 -- 89, 1989 -- 90, 1993 -- 94, 2002 -- 03, 2006 -- 07 UEFA Cup Winners' Cup 1967 -- 68, 1972 -- 73 UEFA Super Cup 5 1989, 1990, 1994, 2003,
2007 Worldwide Intercontinental Cup 1969, 1989, 1990 FIFA Club World Cup 2007
</item 19>

<item 20>
List of NASCAR Manufacturers' champions
In the 60 seasons the Championship has been awarded, only nine different manufacturers have won it. Chevrolet has been the most successful, with 39 titles. The
second most successful is Ford, with 15 titles.
</item 20>

<item 21>
Gregg Groothuis
Gregg Groothuis (born May 1, 1970) is an American professional wrestler, known by his stage name Jack Bull, who competed in North American independent
promotions including Impact Zone Wrestling, the National Wrestling Alliance and Ultimate Pro Wrestling as well as Japanese promotions HUSTLE, New Japan Pro
Wrestling and Pro Wrestling ZERO1.
</item 21>

<item 22>
A Lion's Tale
A Lion's Tale: Around the World in Spandex is an autobiography of professional wrestler, Chris Jericho. It details his life from his early years, to his début
for World Wrestling Entertainment (WWE), on August 9, 1999. The book is followed by a sequel, "", which was released in 2011. A second sequel, "Best in the
World (At What I Have No Idea)", was released in 2014.
</item 22>

<item 23>
Ulises Solís
José Ulises Solís Perez (born August 28, 1981 in Guadalajara, Jalisco, Mexico) is a Mexican professional boxer and is the current IBF light Flyweight champion.
He recently got into a street fight with light middleweight champ Saul Alvarez and had his jaw broken. He plans on pressing charges against Alvarez. His brother
also is current WBA Super Featherweight Champion Jorge Solís.
</item 23>

<item 24>
2017 Wimbledon Championships – Men's Singles
Roger Federer achieved his record eighth Wimbledon and 19th Grand Slam men's singles title, defeating Marin Čilić in the final, 6 -- 3, 6 -- 1, 6 -- 4. Federer
thus became the only male player to win the Wimbledon singles title eight times, as well as only the second man in the Open era, after Björn Borg in 1976, to
win Wimbledon without losing a set. This was Federer's 70th appearance at a Grand Slam, tying the record for male players and a record - breaking 11th men's
singles final at the same Grand Slam tournament. In addition, by virtue of his third - round win over Mischa Zverev, Federer won his 317th Grand Slam singles
match, surpassing Serena Williams' record of 316 match wins and giving him the all - time record for the most Grand Slam singles wins by any player, male or
female. The tournament marked the fifth time that Nadal and Federer won the French Open and Wimbledon respectively in the same year.
</item 24>

<item 25>
2008 World Allround Speed Skating Championships
The 2008 World Allround Speed Skating Championships were held in the indoor arena in Berlin, Germany, on 9 and 10 February 2008. The Dutch skaters Paulien van
Deutekom and Sven Kramer became world champions.
</item 25>

<item 26>
LeBron James
Basketball (2001 -- 2003) Stats at NBA.com Stats at Basketball-Reference.com Medals (hide) Men's basketball Representing the United States Olympic Games 2008
Beijing Team 2012 London Team 2004 Athens Team FIBA World Championship 2006 Japan FIBA Americas Championship 2007 Las Vegas
</item 26>

<item 27>
Extreme Rules (2018)
The card consisted of twelve matches, including two on the pre-show. In the main event, Dolph Ziggler retained the Intercontinental Championship by defeating
Seth Rollins 5 -- 4 in an Iron Man match that went into sudden death overtime. This was the first time that an Intercontinental Championship match was the main
event of a WWE pay - per - view since Backlash in 2001. In the penultimate match, AJ Styles retained the WWE Championship against Rusev. On the undercard, Alexa
Bliss retained the Raw Women's Championship against Nia Jax in an Extreme Rules match, Bobby Lashley defeated Roman Reigns, and Shinsuke Nakamura defeated Jeff
Hardy for the United States Championship.
</item 27>

<item 28>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 28>

<item 29>
List of UEFA club competition winners
Real Madrid hold the record for the most overall titles, with 22 followed by Milan's 17 titles. Spanish teams hold the record for the most wins in each of the
three main UEFA club competitions: Real Madrid, with thirteen European Cup / UEFA Champions League titles; Sevilla, with five UEFA Cup / UEFA Europa League
titles; and Barcelona, with four Cup Winners' Cup titles. Milan share the most Super Cup wins (five) with Barcelona, and the most Intercontinental Cup wins
(three) with Real Madrid. German clubs Hamburg, Schalke 04 and Stuttgart, and Spanish club Villarreal are the record holders by titles won in the UEFA Intertoto
Cup (twice each).
</item 29>

<item 30>
Tim Credeur
Timothy Wallace Credeur II (born July 9, 1977) is a retired American mixed martial artist. He was a cast member of SpikeTV's "The Ultimate Fighter 7" and was
defeated by fellow cast member Jesse Taylor in the semi-finals. He was then brought back into the competition following the disqualification of Taylor. He
fought C.B. Dollaway for a spot in the finals and lost to Dollaway via decision.
</item 30>

<item 31>
List of Indian Premier League seasons and results
Indian Premier League (IPL) Countries India Administrator IPL Governing Council, BCCI Format Twenty20 First tournament 2008 Last tournament 2017 Next tournament
2018 Tournament format Double round - robin league and Playoffs Number of teams 8 Current champion Mumbai Indians (3rd title) Most successful Mumbai Indians
(2013, 2015, 2017) Most runs Suresh Raina (4540) Most wickets Lasith Malinga (154) TV List of broadcasters Website iplt20.com 2017 IPL season
</item 31>

<item 32>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 32>

<item 33>
List of IIHF World Championship medalists
As of 2016, 81 tournaments have been staged. From 1920 to 1930, the Winter Olympic Games Ice Hockey Tournaments held counted as the World Championships and no
tournaments in between were held. No championships were held from 1940 to 1946 due to World War II, nor during the Olympic years 1980, 1984 and 1988. Ten
nations have won a gold medal at the World Championships and a total of fourteen have won medals. Canada has won 48 medals, the most of any nation. The Soviet
Union, which began competing in 1954 and last competed in 1991, captured a medal in every tournament they entered. In winning the 2006 World Championships,
Sweden became the first nation in sports history to win an Olympic gold as well as a separate World Championship in the same season.
</item 33>

<item 34>
2016 NCAA Division I Baseball Tournament
With each team winning a game in the championship series to force a winner - take - all Game 3, the tournament reached the maximum of 17 games for the first
time since 2003 when the finals expanded to best - of - three format (as opposed to a single, winner - take - all championship game). Coastal Carolina won the
deciding game, 4 - 3, becoming the first team since 1956 to win the title in its first CWS appearance. Coastal Carolina won six elimination games in NCAA
post-season play -- one in a Regional, three in the CWS double - elimination bracket, and two in the Championship Series. The runner - up, Arizona, won six
elimination games -- three in a Regional and three in the CWS double - elimination bracket, but lost their 7th, the last game of the Championship Series.
</item 34>

<item 35>
Kobe Bryant
Bryant was voted the league MVP in 2008 and led his team to the 2008 NBA Finals as the first seed in the Western Conference. In the 2008 Summer Olympics, he won
a gold medal as a member of the U.S. men's basketball team, occasionally referred to as ``The Redeem Team ''. He won another gold medal at the 2012 Summer
Olympics. He led the Lakers to two more championships in 2009 and 2010, winning the Finals MVP award on both occasions.
</item 35>

<item 36>
Indian Premier League
Indian Premier League (IPL) Official IPL logo Countries India Administrator BCCI Format Twenty20 First tournament 2008 Last tournament 2017 Next tournament 2018
Tournament format Double round - robin league and Playoffs Number of teams 8 Current champion Mumbai Indians (3rd title) Most successful Mumbai Indians (3
titles) Most runs Suresh Raina (4658) Most wickets Lasith Malinga (154) TV List of broadcasters Website iplt20.com 2018 IPL season
</item 36>

<item 37>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 37>

<item 38>
Jim Ricca
James Emanuel "Big Jim" Ricca (October 8, 1927 – February 11, 2007) was a professional American football defensive tackle and guard for six seasons in the
National Football League for the Washington Redskins, Philadelphia Eagles and Detroit Lions.
</item 38>

<item 39>
Cleveland Browns
Since resuming operations in 1999, the Browns have struggled to find success. They have had only two winning seasons (in 2002 and 2007), one playoff appearance
(2002), and no playoff wins. The franchise has also been noted for a lack of stability with quarterbacks, having started 28 players in the position since 1999.
Through the end of the 2017 season, the Browns' win -- loss record since returning to the NFL in 1999 is 88 -- 216. In 2017, the Browns became only the second
team in league history to finish a season with an 0 -- 16 record, joining the 2008 Detroit Lions, and after the Buffalo Bills broke their 17 - year playoff
drought in 2017, the Browns now also hold the longest active playoff drought in the NFL, at 15 seasons.
</item 39>

<item 40>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26, with a tie in - between the 14th and 15th win. The record for the
longest winning streak by an American League team is held by the 2017 Cleveland Indians at 22. The Chicago Cubs franchise has won 21 games twice, once in 1880
when they were the Chicago White Stockings and once in 1935.
</item 40>

<item 41>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 41>

<item 42>
Kobe Bryant
5 × NBA champion (2000 -- 2002, 2009, 2010) 2 × NBA Finals MVP (2009, 2010) NBA Most Valuable Player (2008) 18 × NBA All - Star (1998, 2000 -- 2016) 4 × NBA All
- Star Game MVP (2002, 2007, 2009, 2011) 11 × All - NBA First Team (2002 -- 2004, 2006 -- 2013) 2 × All - NBA Second Team (2000, 2001) 2 × All - NBA Third Team
(1999, 2005) 9 × NBA All - Defensive First Team (2000, 2003, 2004, 2006 -- 2011) 3 × NBA All - Defensive Second Team (2001, 2002, 2012) 2 × NBA scoring champion
(2006, 2007) NBA Slam Dunk Contest champion (1997) NBA All - Rookie Second Team (1997) Naismith Prep Player of the Year (1996)
</item 42>

<item 43>
Professional wrestling
Most wrestling matches last for a set number of falls, with the first side to achieve the majority number of pinfalls, submissions, or countouts being the
winner. Historically, matches were wrestled to 3 falls ("best 2 out of 3") or 5 falls ("best 3 out of 5"). The standard for modern matches is one fall. However,
even though it is now standard, many announcers will explicitly state this (e.g. "The following contest is set for one fall with a 20-minute time limit"). These
matches are given a time limit; if not enough falls are scored by the end of the time limit, the match is declared a draw. Modern matches are generally given a
10- to 30-minute time limit for standard matches; title matches can go for up to one hour. British wrestling matches held under Admiral-Lord Mountevans rules
are 2 out of 3 falls.
</item 43>

<item 44>
The New Day (professional wrestling)
The stable originally debuted on the July 21, 2014 episode of Raw, but made their official television debut as The New Day in November 2014. On April 2015 at
Extreme Rules, they won their first WWE Tag Team Championship. They lost the championship to The Prime Time Players the following month at Money in the Bank,
but won it back in August at SummerSlam; their second reign became the longest in the title's history, the first to last more than a year, and the last with the
title being the sole tag team championship in WWE. On December 14, 2016, they became the longest reigning tag team champions in WWE history (beating
Demolition's 28 - year - old record of 478 days with WWE's original World Tag Team Championship) and the longest reigning champions for any WWE championship
over the last two decades; they lost the renamed Raw Tag Team Championship four days later to Cesaro and Sheamus. After being drafted to SmackDown in April
2017, they went on to capture the SmackDown Tag Team Championship on two separate occasions.
</item 44>

<item 45>
Roger Federer
Federer has won a record eight Wimbledon titles, a joint - record six Australian Open titles, a record five consecutive US Open titles, and one French Open
title. He is one of eight men to have captured a career Grand Slam. Federer has reached a record 30 men's singles Grand Slam finals, including 10 in a row from
the 2005 Wimbledon Championships to the 2007 US Open. He reached the semifinals at 23 consecutive Grand Slam tournaments, from the 2004 Wimbledon Championships
through to the 2010 Australian Open. Federer has also won a record six ATP Finals, 27 ATP World Tour Masters 1000 titles, and a record 20 ATP World Tour 500
titles. Given these achievements, many players and analysts consider Federer the greatest tennis player of all time.
</item 45>

<item 46>
Winning streak
The longest winning streak in Major League Baseball that does not include a tie is 22 games, achieved by the Cleveland Indians in 2017, which is also the
longest winning streak in the American League. The National League record for consecutive wins without a tie is 21 games, by the 1935 Chicago Cubs.
</item 46>

<item 47>
List of oldest surviving professional wrestlers
6 Mitsuo Momota 7004252230000000000 ♠ 69 years, 21 days September 21, 1948 Most recent match took place at the Wrestle - 1 card on May 14, 2017, in Japan. 7
Yoshiaki Fujiwara 7004250050000000000 ♠ 68 years, 168 days April 27, 1949 Makes occasional appearances in Japan as of 2017. 8 Kevin Sullivan 7004248230000000000
♠ 67 years, 351 days October 26, 1949 Most recent match took place on June 9, 2017 at H2O Wrestling in Williamstown, New Jersey. 9 Jerry Lawler
7004247890000000000 ♠ 67 years, 317 days November 29, 1949 Wrestles in independent shows and is currently a color commentator for WWE. 10 Gran Hamada
7004244260000000000 ♠ 66 years, 319 days November 27, 1950 Makes occasional appearances in Japan as of 2017.
</item 47>

<item 48>
List of WWE Intercontinental Champions
Overall, there have been 78 different Intercontinental Champions. Chris Jericho holds the record for the most reigns with nine, The Honky Tonk Man holds the
longest reign at 454 days. Only three other wrestlers -- Pedro Morales, Don Muraco, and Randy Savage -- have held the championship for a continuous reign of
more than a year. The current champion is The Miz, who is in his seventh reign. He won the championship by defeating Dean Ambrose at Extreme Rules in Baltimore,
Maryland on June 4, 2017.
</item 48>

<item 49>
World Snooker Championship
The World Snooker Championship is the leading snooker tournament both in terms of prestige and prize money. The first championship was held in 1927 and was won
by Joe Davis. Davis won the first 15 championships before retiring from the event, undefeated, after his 1946 success. In the 1950s snooker went into a period
of decline and the championship was not held after 1952, although an unofficial championship was held until 1957. In 1964 the championship was revived on a
challenge basis and in 1969 the championship became a knock - out event again. Since 1977 it has been played at the Crucible Theatre in Sheffield, England. The
tournament is currently played over 17 days and ends on the first Monday in May. In the modern era (since 1969), the best record is that of Stephen Hendry, who
won the title seven times. Steve Davis and Ray Reardon both won six times while Ronnie O'Sullivan has won five titles. The current champion is Mark Selby, who
has won the tournament three times.
</item 49>
=== END ITEM id=46249f74055d6294 ===

=== ITEM id=dd028296b5402b4e ===
Gold sentences and facts:
Sentence 0: The Allegory of Isabella d'Este's Coronation is a painting by the Italian Renaissance painter Lorenzo Costa the Elder, dating to about 1505-1506. It is displayed in the Louvre Museum of Paris, France.
  Fact 0.0: The Allegory of Isabella d'Este's Coronation is a painting by Lorenzo Costa the Elder.
  Fact 0.1: Lorenzo Costa the Elder is an Italian Renaissance painter.
  Fact 0.2: The Allegory of Isabella d'Este's Coronation dates to about 1505-1506.
  Fact 0.3: The Allegory of Isabella d'Este's Coronation is displayed in the Louvre Museum of Paris, France.
Sentence 1: Lorenzo Costa the Younger (1537–1583) was an Italian painter of the Renaissance period, active in his native city of Mantua.
  Fact 1.0: Lorenzo Costa the Younger lived from 1537 to 1583.
  Fact 1.1: Lorenzo Costa the Younger was an Italian painter of the Renaissance period.
  Fact 1.2: Lorenzo Costa the Younger was active in his native city of Mantua.

Retrieved items:
<item 1>
Marsuppini Coronation
The Marsuppini Coronation is a painting of the Coronation of the Virgin by the Italian Renaissance painter Filippo Lippi, dating to after 1444. It is in the
Pinacoteca Vaticana, Rome.
</item 1>

<item 2>
The Crucifixion of St Julia
The Crucifixion of St Julia is a triptych by the Dutch painter Hieronymus Bosch. Like many Bosch paintings, the date of this work was long disputed, until
dendochronologic analysis assigned it to around 1497. It is housed at the Palazzo Ducale in Venice.
</item 2>

<item 3>
The Entombment (Titian, 1559)
The Entombment is a 1559 painting by Titian, commissioned by Philip II of Spain. In this painting, Tizian uses the mature style characterized by the use of
broad brushwork and brilliant colours. The figure holding Christ body is Nicodemus, the Jewish elder that secretly visited Jesus at night to learn about his
teachings. The figure of Nicodemus bears the traits of the artist himself. This could have been inspired by Michelangelo's idea in his unfinished Pietà from
1550, depicting himself as Nicodemus, supporting the body of Christ displayed in the Cathedral in Florence. The stone sarcophagus where Christ body is placed is
decorated with depictions of Cain and Abel and the Sacrifice of Isaac - themes that according to the Christian faith predicted the sacrifice of Jesus.
</item 3>

<item 4>
Allegory of Isabella d'Este's Coronation
The Allegory of Isabella d'Este's Coronation is a painting by the Italian Renaissance painter Lorenzo Costa the Elder, dating to about 1505-1506. It is
displayed in the Louvre Museum of Paris, France.
</item 4>

<item 5>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 5>

<item 6>
Giovanni Gioseffo dal Sole
Giovanni Gioseffo dal Sole (10 December 1654 – 22 July 1719) was an Italian painter and engraver from Bologna, active in the late-Baroque period. Upon the death
of Carlo Cignani, Gioseffo dal Sole became among the most prominent painters in Bologna, described as the "Guido Moderno".
</item 6>

<item 7>
Alboin
Alboin was probably born in the 530s in Pannonia, the son of Audoin and his wife, Rodelinda. She may have been the niece of King Theodoric and betrothed to
Audoin through the mediation of Emperor Justinian. Like his father, Alboin was raised a pagan, although Audoin had at one point attempted to gain Byzantine
support against his neighbours by professing himself a Christian. Alboin took as his first wife the Christian Chlothsind, daughter of the Frankish King
Chlothar. This marriage, which took place soon after the death of the Frankish ruler Theudebald in 555, is thought to reflect Audoin's decision to distance
himself from the Byzantines, traditional allies of the Lombards, who had been lukewarm when it came to supporting Audoin against the Gepids. The new Frankish
alliance was important because of the Franks' known hostility to the Byzantine empire, providing the Lombards with more than one option.
</item 7>

<item 8>
Delio Tessa
Delio Tessa (18 November 1886 – 21 September 1939) was an Italian poet from Milan. He is the most renowned writer in the Milanese dialect after Carlo Porta. The
originality of his poetry stands mostly in his expressionism and his satirical (both sad and ironical) way to depict Death. His masterpiece is "L'è el dì di
Mort, alegher!" ("It's the day of the Dead, be happy!", a collection of his lyrics, 1932). Stylistically, he uses massively "enjambements" and parentheticals;
he mixes Milanese dialect (a dialect of Western Lombard language spoken in the city and in the Hinterland) with Italian and foreign languages such as French and
English, making them rhyme, too.
</item 8>

<item 9>
Balbi Holy Conversation
Balbi Holy Conversation (, also known as Titian Madonna and Child with Sts Catherine and Dominic and a Donor) is an oil painting by the Italian late Renaissance
painter Titian, dated to around 1513, and now held at the Fondazione Magnani-Rocca in Traversetolo, near Parma, northern Italy.
</item 9>

<item 10>
Napoleon
Napoleon's coronation took place on December 2, 1804. Two separate crowns were brought for the ceremony: a golden laurel wreath recalling the Roman Empire and a
replica of Charlemagne's crown. Napoleon entered the ceremony wearing the laurel wreath and kept it on his head throughout the proceedings. For the official
coronation, he raised the Charlemagne crown over his own head in a symbolic gesture, but never placed it on top because he was already wearing the golden
wreath. Instead he placed the crown on Josephine's head, the event commemorated in the officially sanctioned painting by Jacques-Louis David. Napoleon was also
crowned King of Italy, with the Iron Crown of Lombardy, at the Cathedral of Milan on May 26, 1805. He created eighteen Marshals of the Empire from amongst his
top generals to secure the allegiance of the army.
</item 10>

<item 11>
Leonora Dori
Leonora Dori Galigaï (19 May 1568 – 8 July 1617) was a French courtier of Italian origin, an influential favourite of the French regent Marie de' Medici, mother
of King Louis XIII of France. Galigaï was married to Concino Concini, the later marquis and then marshal d'Ancre, during Marie's reign as Queen Mother and
Regent of France.
</item 11>

<item 12>
Santa Maria in Porto Altarpiece
The Santa Maria in Porto Altarpiece is a painting by the Italian Renaissance painter Ercole de' Roberti, executed in 1479-1481 and housed in the Pinacoteca di
Brera, Milan, northern Italy.
</item 12>

<item 13>
Giovanni Pisano
Born in Pisa, Giovanni Pisano was the son of the famous sculptor Nicola Pisano. He received his training in the workshop of his father and in 1265–1268 he
worked with his father on the pulpit in Siena Cathedral. His next major work with his father was the fountain "Fontana Maggiore" in Perugia (completed 1278).
Nicola Pisano is thought to have died either around 1278 or in 1284 when Giovanni took up residence in Siena. These first works were made in Nicola's style and
it is difficult to separate the contributions of the two artists. However the "Madonna with Child" can be attributed with certainty to Giovanni, showing a new
style with a certain familiarity between Mother and Child.
</item 13>

<item 14>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 14>

<item 15>
Muslim world
Dante Alighieri's Divine Comedy, derived features of and episodes about Bolgia from Arabic works on Islamic eschatology: the Hadith and the Kitab al-Miraj
(translated into Latin in 1264 or shortly before as Liber Scale Machometi) concerning the ascension to Heaven of Muhammad, and the spiritual writings of Ibn
Arabi. The Moors also had a noticeable influence on the works of George Peele and William Shakespeare. Some of their works featured Moorish characters, such as
Peele's The Battle of Alcazar and Shakespeare's The Merchant of Venice, Titus Andronicus and Othello, which featured a Moorish Othello as its title character.
These works are said to have been inspired by several Moorish delegations from Morocco to Elizabethan England at the beginning of the 17th century.
</item 15>

<item 16>
Artaserse (Vinci)
Artaserse is an opera ("dramma per musica") in three acts composed by Leonardo Vinci to an Italian libretto by Metastasio. This was the first of many musical
settings of arguably Metastasio's most popular libretto, and Vinci and Metastasio were known to have collaborated closely for the world premiere of the opera in
Rome. This was the last opera Vinci composed before his death, and also considered to be his masterpiece, and is known among baroque opera enthusiasts for its
florid vocal lines and taxing tessituras. It premiered during the carnival season on 4 February 1730 at the Teatro delle Dame in Rome. As women were banned from
the opera stage in Rome in the 18th century, all the female roles in the original production were taken up by castrati. However, subsequent 18th-century
productions outside Rome included women in the cast.
</item 16>

<item 17>
Bartolini Salimbeni Annunciation
The Bartolini Salimbeni Annunciation (Italian: "Annunciazione Bartolini Salimbeni") is a painting by the Italian Gothic painter Lorenzo Monaco, completed just
before his death (1420–1424) and housed in the Bartolini Salimbeni Chapel of the church of Santa Trinita, Florence, Italy.
</item 17>

<item 18>
Mercedes of Orléans
Maria de las Mercedes of Orléans (24 June 1860 – 26 June 1878) was Queen of Spain as the first wife of King Alfonso XII. She was born in Madrid, the daughter of
Antoine of Orléans, Duke of Montpensier, and of Infanta Luisa Fernanda of Spain.
</item 18>

<item 19>
Holy Allegory
The Holy Allegory is a painting by the Italian Renaissance master Giovanni Bellini, dating from c. 1490 to 1500. It is in the Uffizi gallery in Florence, Italy.
</item 19>

<item 20>
Alboin
However, the "Prosopography of the Later Roman Empire" interprets events and sources differently, believing that Alboin married Chlothsind when already a king
in or shortly before 561, the year of Chlothar's death.
</item 20>
=== END ITEM id=dd028296b5402b4e ===

=== ITEM id=029c38d76cb6b03d ===
Gold sentences and facts:
Sentence 0: Communications of the ACM is the monthly journal of the Association for Computing Machinery (ACM). It was established in 1958, with Saul Rosen as its first managing editor. It is sent to all ACM members.
  Fact 0.0: Communications of the ACM is the monthly journal of the Association for Computing Machinery (ACM).
  Fact 0.1: Communications of the ACM was established in 1958.
  Fact 0.2: Saul Rosen was the first managing editor of Communications of the ACM.
  Fact 0.3: Communications of the ACM is sent to all ACM members.
Sentence 1: ACM SIGGRAPH convenes the annual SIGGRAPH conference, attended by tens of thousands of computer professionals. The organization also sponsors other conferences around the world, and regular events are held by its professional and student chapters in several countries.
  Fact 1.0: ACM SIGGRAPH convenes the annual SIGGRAPH conference.
  Fact 1.1: The annual SIGGRAPH conference is attended by tens of thousands of computer professionals.
  Fact 1.2: ACM SIGGRAPH sponsors other conferences around the world.
  Fact 1.3: ACM SIGGRAPH's professional chapters hold regular events in several countries.
  Fact 1.4: ACM SIGGRAPH's student chapters hold regular events in several countries.

Retrieved items:
<item 1>
Deborah Estrin
Estrin has received numerous academic and popular recognitions for her research. She was named one of "Popular Science"'s "Brilliant 10" in 2003. In 2007, she
was elected a Fellow of the American Academy of Arts and Sciences, and in 2009 was inducted into the National Academy of Engineering. She is a fellow of the ACM
and the IEEE.
</item 1>

<item 2>
De Stijl
"De Stijl" is also the name of a journal that was published by the Dutch painter, designer, writer, and critic Theo van Doesburg that served to propagate the
group's theories. Along with van Doesburg, the group's principal members were the painters Piet Mondrian, Vilmos Huszár, Bart van der Leck, and the architects
Gerrit Rietveld, Robert van 't Hoff, and J. J. P. Oud. The artistic philosophy that formed a basis for the group's work is known as "Neoplasticism"—the new
plastic art (or "Nieuwe Beelding" in Dutch).
</item 2>

<item 3>
Andries Bonger
Andries Bonger (20 May 1861 – 20 January 1936), nicknamed "Dries", was Johanna van Gogh-Bonger's favorite brother. Bonger was a friend of his future
brother-in-law Theo van Gogh in Paris. It was through Andries that Johanna and Theo met. He also knew Vincent van Gogh who called him André in letters.
</item 3>

<item 4>
NRC Handelsblad
NRC Handelsblad (), often abbreviated to NRC, is a daily evening newspaper published in the Netherlands by NRC Media. It is generally accepted as the country's
newspaper of record.
</item 4>

<item 5>
Johannes van Dam
Johannes van Dam (Amsterdam 9 October 1946 - Amsterdam 18 September 2013) was a Dutch journalist and the country's best-known writer on food. Van Dam wrote a
regular column on food for the national daily "Het Parool" for almost 25 years.
</item 5>

<item 6>
Communications of the ACM
Communications of the ACM is the monthly journal of the Association for Computing Machinery (ACM). It was established in 1958, with Saul Rosen as its first
managing editor. It is sent to all ACM members.
</item 6>

<item 7>
ACM SIGGRAPH
ACM SIGGRAPH convenes the annual SIGGRAPH conference, attended by tens of thousands of computer professionals. The organization also sponsors other conferences
around the world, and regular events are held by its professional and student chapters in several countries.
</item 7>

<item 8>
Van Riebeeck Society
The Van Riebeeck Society is a South African organisation founded in 1918, setting itself the goal of republishing historical primary sources and making these
available to the average reader. With rare exceptions a new volume has been published annually. Fees from subscribing members finance the publications. The
Society's publications maintain a high academic standard and it has produced valuable Africana.
</item 8>

<item 9>
De Krant
Maandblad de Krant (formerly de Hollandse Krant) is a monthly magazine for Dutch immigrants in Canada and the United States. Since April 2008 it has been
published by Mokeham Publishing Inc. First in Penticton, British Columbia, in 2013 the publishing firm relocated to Oakville, Ontario. Previously it was
published by the Timmer Publishing Company in Langley. Maandblad de Krant is also known to its readers as De Krant, which is Dutch for "the Newspaper". It is
printed in a tabloid newspaper format and is the only North American publication that caters to Dutch immigrants. De Krant has a monthly column in West Frisian,
covering a quarter page. It is the only publication in North America that publishes original material in the West Frisian language.
</item 9>

<item 10>
Andries de Graeff
Free Imperial Knight Andries de Graeff (19 February 1611 – 30 November 1678) was a very powerful member of the Amsterdam branch of the De Graeff - family during
the Dutch Golden Age. He became a mayor of Amsterdam and a powerful Amsterdam regent after the death of his older brother Cornelis de Graeff. Like him and their
father Jacob Dircksz de Graeff he opposed the house of Orange. In the mid-17th century he controlled the finances and politics.
</item 10>
=== END ITEM id=029c38d76cb6b03d ===
