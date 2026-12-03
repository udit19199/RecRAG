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

=== ITEM id=ca068ca959fe8948 ===
Gold sentences and facts:
Sentence 0: Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations (Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
  Fact 0.0: The Federal Republic of Yugoslavia was formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia.
  Fact 0.1: The Federal Republic of Yugoslavia existed from 1992 to 2002.
  Fact 0.2: Due to a UN ban, the Federal Republic of Yugoslavia was allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics.
  Fact 0.3: The Federal Republic of Yugoslavia was not allowed to compete at the 1994 Winter Olympics.
  Fact 0.4: Two of the successor nations of Yugoslavia, Croatia and Slovenia, began to compete as independent teams at the Olympics starting at the 1992 Winter Games.
  Fact 0.5: Bosnia and Herzegovina began to compete as an independent team at the 1992 Summer Games.
  Fact 0.6: As of the 2008 Summer Olympics, all six successor nations of Yugoslavia have participated independently.
  Fact 0.7: The six successor nations of Yugoslavia are former socialist republics.
  Fact 0.8: Kosovo is a former autonomous province.
  Fact 0.9: Kosovo made its Olympic debut as an independent national team at the 2016 Summer Olympics.
Sentence 1: Aleksandar "Saša" Petrović (14 January 1929 – 20 August 1994) was a French-born acclaimed Serbian and Yugoslav film director who was one of the leading European directors in the 1960s and one of the major figures of the Yugoslav Black Wave. Two of his films were nominated for the Academy Award for Best Foreign Language Film: "Three" in 1966 and "I Even Met Happy Gypsies" ("Feather Gatherers") in 1967. The latter (original title "Skupljaci perja") was the first movie that presented the existence of Gypsies in society and everyday life; it was also the first full-feature film where Gypsies spoke their own language, Roma. Most roles were interpreted by real Gypsies; this was their movie. "As a child, I observed them and saw in these people faith and irrationality," said Petrović "I Even Met Happy Gypsies" won the FIPRESCI Prize and the Grand Prize of the Jury at the Cannes Film Festival; it also received a nomination for a Golden Globe. In 1967 Petrović was a member of the jury at the 17th Berlin International Film Festival.
  Fact 1.0: Aleksandar 'Saša' Petrović was born on 14 January 1929 and died on 20 August 1994.
  Fact 1.1: Aleksandar 'Saša' Petrović was a French-born acclaimed Serbian and Yugoslav film director.
  Fact 1.2: Aleksandar 'Saša' Petrović was one of the leading European directors in the 1960s.
  Fact 1.3: Aleksandar 'Saša' Petrović was one of the major figures of the Yugoslav Black Wave.
  Fact 1.4: Two films of Aleksandar 'Saša' Petrović were nominated for the Academy Award for Best Foreign Language Film.
  Fact 1.5: The film 'Three' was nominated for the Academy Award for Best Foreign Language Film in 1966.
  Fact 1.6: The film 'I Even Met Happy Gypsies' was nominated for the Academy Award for Best Foreign Language Film in 1967.
  Fact 1.7: The original title of 'I Even Met Happy Gypsies' is 'Skupljaci perja'.
  Fact 1.8: The film 'I Even Met Happy Gypsies' was the first movie that presented the existence of Gypsies in society and everyday life.
  Fact 1.9: The film 'I Even Met Happy Gypsies' was the first full-feature film where Gypsies spoke their own language, Roma.
  Fact 1.10: Most roles in 'I Even Met Happy Gypsies' were interpreted by real Gypsies.
  Fact 1.11: The film 'I Even Met Happy Gypsies' was the Gypsies' own movie.
  Fact 1.12: Aleksandar 'Saša' Petrović said: 'As a child, I observed them and saw in these people faith and irrationality.'
  Fact 1.13: The film 'I Even Met Happy Gypsies' won the FIPRESCI Prize.
  Fact 1.14: The film 'I Even Met Happy Gypsies' won the Grand Prize of the Jury at the Cannes Film Festival.
  Fact 1.15: The film 'I Even Met Happy Gypsies' received a nomination for a Golden Globe.
  Fact 1.16: In 1967 Aleksandar 'Saša' Petrović was a member of the jury at the 17th Berlin International Film Festival.
Sentence 2: And Love Has Vanished () is a 1961 Yugoslavian drama film directed by Aleksandar Petrović. It was entered into the 1962 Cannes Film Festival.
  Fact 2.0: And Love Has Vanished is a 1961 Yugoslavian drama film.
  Fact 2.1: And Love Has Vanished was directed by Aleksandar Petrović.
  Fact 2.2: And Love Has Vanished was entered into the 1962 Cannes Film Festival.
Sentence 3: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 3.0: Serbian is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 3.1: Serbian is the official language of Serbia.
  Fact 3.2: Serbian is co-official in the territory of Kosovo.
  Fact 3.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 3.4: Serbian is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population.
  Fact 3.5: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.

Retrieved items:
<item 1>
Somalia at the 2008 Summer Olympics
Somalia sent a delegation to compete at the 2008 Summer Olympics in Beijing, China. The country's participation at Beijing marked its seventh in the Summer
Olympics since its debut in 1972 Games. The delegation included two track and field athletes: sprinter Samiya Yuusf Omar and long-distance runner Abdinasir Said
Ibrahim. Neither athlete progressed past the first round of their respective competitions. Omar's story, having trained in Mogadishu during the Somali Civil
War, was covered by the media at the time, and later featured in a graphic novel following her death.
</item 1>

<item 2>
1958 Asian Games
A record total of 1,820 athletes representing 20 member nations of the Asian Games Federation participated in the Games. The number of participating countries
was also greatest in comparison to the first two editions of the Games.
</item 2>

<item 3>
North Korea at the Olympics
North Korea (Democratic People's Republic of Korea) first participated at the Olympic Games in 1964, appearing only in the Winter Olympic Games that year. Eight
years later in 1972, the nation first participated at the Summer Olympic Games. Since then, the nation has appeared in every Summer Games, except when North
Korea joined the Soviet - led boycott of the 1984 Summer Olympics, and when they boycotted the 1988 Games in Seoul, South Korea.
</item 3>

<item 4>
Athletics at the 1908 Summer Olympics – Men's 3 miles team race
The men's 3 miles team race was a unique event featured only at the 1908 Summer Olympics in London. In the team race, each competing nation sent five athletes.
For each heat, the top three athletes from each nation had their placings counted as part of the team score, though good performances by the other two could
also help the team by worsening the scores of other teams. Team scores were arrived at by adding the rankings of the top three runners from the team, with low
scores being desirable. Thus, a team that took the first three places in a heat would receive 1+2+3=6 points, the best possible score.
</item 4>

<item 5>
Yugoslavia at the Olympics
Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to
compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations
(Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer
Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous
province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
</item 5>

<item 6>
1980 Summer Olympics boycott
The 1980 Summer Olympics boycott was one part of a number of actions initiated by the United States to protest the Soviet invasion of Afghanistan. The Soviet
Union, which hosted the 1980 Summer Olympics, and other countries would later boycott the 1984 Summer Olympics in Los Angeles.
</item 6>

<item 7>
Zimbabwe at the Olympics
Zimbabwe participated for the first time at the Olympic Games under its current name in 1980, and has sent athletes to compete in every Summer Olympic Games
since then. Previously, it competed at the Games under the name Rhodesia in 1928, 1960 and 1964. The 2014 Winter Olympics in Sochi marked Zimbabwe's first
participation at the Winter Olympic Games, with Oskar Hauser, the Austrian born Zimbabwean, participating in the biathlon.
</item 7>

<item 8>
United States men's national basketball team
1982) Bronze: (1974, 1990, 1998, 2006) FIBA AmeriCup Appearances 9 Medals Gold: (1992, 1993, 1997, 1999, 2003, 2007, 2017) Silver: (1989) Uniforms Home
Alternate Away First international United States 2 -- 0 Spain (forfeit) Berlin, Germany -- August 7, 1936 Biggest win United States 156 -- 73 Nigeria London,
United Kingdom -- August 2, 2012 Biggest defeat United States 37 -- 62 Soviet Union Santiago, Chile -- January 28, 1959
</item 8>

<item 9>
Albania at the Olympics
Albania first participated at the Summer Olympic Games in 1972. They missed the next four games, two of them due to the 1980 and 1984 boycotts, but returned for
the 1992 games in Barcelona. They have appeared in all games since then. They made their Winter Olympic Games debut in 2006. Albania normally competes in events
that include swimming, athletics, weightlifting, shooting and wrestling. The country has not yet won an Olympic medal, and along with Bosnia and Herzegovina, it
is the only European non-microstate without an Olympic medal. They have been represented by the Albanian National Olympic Committee since 1972.
</item 9>

<item 10>
1952 Winter Olympics
Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games
for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not
participate in the 1952 Games.
</item 10>

<item 11>
Lacrosse at the 1932 Summer Olympics
Lacrosse was a demonstration sport at the 1932 Summer Olympics in Los Angeles. Teams from Canada and the United States played three games, with the team from
the United States winning the series 2 games to 1. Games were played in the new Los Angeles Memorial Coliseum in front of large crowds.
</item 11>

<item 12>
Olympic Games ceremony
Each country's delegation is led by a sign with the name of their country and by their nation's flag. Traditionally, Greece always enters first and leads the
parade because of its historical status as the progenitor of the Olympics, and the host nation enters last. All other participating teams enter after Greece and
before the host nation, in order according to a language selected by the organizing committee for those games, which is usually the dominant language in the
area of the host city. Announcers announce each country's name in English, French and the dominant language of the area of the host city, if neither English nor
French is the dominant language.
</item 12>

<item 13>
Figure skating
The ISU was founded in 1892. The first European Championships were held in 1891, and the first World Championships were held in 1896 and won by Gilbert Fuchs.
Only men competed in these events. In 1902, a woman, Madge Syers, entered the World competition for the first time, finishing second. The ISU quickly banned
women from competing against men, but established a separate competition for ``ladies ''in 1906. Pair skating was introduced at the 1908 World Championships,
where the title was won by Anna Hübler / Heinrich Burger. Figure skating's Olympic debut came at the 1908 Summer Olympics -- it was the first winter sport
introduced to the Olympics.
</item 13>

<item 14>
Moldova at the 1996 Summer Olympics
Moldova competed in the Summer Olympic Games as an independent nation for the first time at the 1996 Summer Olympics in Atlanta, United States. Previously,
Moldovan athletes competed for the Unified Team at the 1992 Winter Olympics.
</item 14>

<item 15>
Estonia
Sport plays an important role in Estonian culture. After declaring independence from Russia in 1918, Estonia first competed as a nation at the 1920 Summer
Olympics, although the National Olympic Committee was established in 1923. Estonian athletes took part of the Olympic Games until the country was annexed by the
Soviet Union in 1940. The 1980 Summer Olympics Sailing regatta was held in the capital city Tallinn. After regaining independence in 1991, Estonia has
participated in all Olympics. Estonia has won most of its medals in athletics, weightlifting, wrestling and cross-country skiing. Estonia has had very good
success at the Olympic games given the country's small population. Estonia's best results were being ranked 13th in the medal table at the 1936 Summer Olympics,
and 12th at the 2006 Winter Olympics.
</item 15>

<item 16>
2004 Summer Olympics
The Games saw 10,625 athletes compete, some 600 more than expected, accompanied by 5,501 team officials from 201 countries. There were 301 medal events in 28
different sports. Athens 2004 marked the first time since the 1996 Summer Olympics that all countries with a National Olympic Committee were in attendance. 2004
also marked the return of the Olympic Games to the city where they began. Having previously hosted the Olympics in 1896, Athens became one of only four cities
to have hosted the Summer Olympic Games on two separate occasions at the time (together with Paris, London and Los Angeles
</item 16>

<item 17>
Jamaica at the 1980 Summer Olympics
Jamaica competed at the 1980 Summer Olympics in Moscow, USSR. 18 competitors, 11 men and 7 women, took part in 15 events in 2 sports. The Russian alphabet and
Japan's participation in the American-led boycott of the games placed it last before the host nation in the Parade of Nations.
</item 17>

<item 18>
Baseball at the 1984 Summer Olympics
Baseball at the 1984 Summer Olympics was a demonstration sport. Although single exhibition games had been played in conjunction with five previous Olympics, it
was the first time that the sport was officially included in the program, and also the first time that the sport was played in Olympics held in the United
States. Eight teams competed in Los Angeles, California in the tournament. Games were held at Dodger Stadium. Cuba, after winning the gold medal at the 1983 Pan
American Games, was to participate, but did not as a result of the Soviet-led boycott.
</item 18>

<item 19>
List of IIHF World Championship medalists
As of 2016, 81 tournaments have been staged. From 1920 to 1930, the Winter Olympic Games Ice Hockey Tournaments held counted as the World Championships and no
tournaments in between were held. No championships were held from 1940 to 1946 due to World War II, nor during the Olympic years 1980, 1984 and 1988. Ten
nations have won a gold medal at the World Championships and a total of fourteen have won medals. Canada has won 48 medals, the most of any nation. The Soviet
Union, which began competing in 1954 and last competed in 1991, captured a medal in every tournament they entered. In winning the 2006 World Championships,
Sweden became the first nation in sports history to win an Olympic gold as well as a separate World Championship in the same season.
</item 19>

<item 20>
Kazakhstan at the Olympics
Kazakhstan first participated at the Olympic Games as an independent nation in 1994, and has sent athletes to compete in every Games since then. Prior to the
dissolution of the Soviet Union, Kazakh athletes competed as part of the Soviet Union at the Olympics, and were also part of the Unified Team in 1992.
</item 20>
=== END ITEM id=ca068ca959fe8948 ===

=== ITEM id=d337bb4feba3f2d1 ===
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
Tim Scott (baseball)
Drafted by the Los Angeles Dodgers in the 2nd round of the 1984 MLB amateur draft, Scott made his Major League Baseball debut with the San Diego Padres on June
25, 1991. His final game in the major leagues came on July 2, 1997. His first professional season was in 1984, playing for Los Angeles' rookie league Great
Falls Dodgers. He played his last professional season in 2001, playing for the New York Yankees' Triple-A Columbus Clippers.
</item 1>

<item 2>
1999 Major League Baseball draft
Massachusetts) 18 Richard Stahl Baltimore Orioles Newton County HS (Covington, Georgia) 19 Alex Ríos Toronto Blue Jays OF San Pedro Martin HS (Guaynabo, PR) 20
Vince Faison San Diego Padres OF Toombs County HS (Lyons, Georgia) 21 Larry Bigbie Baltimore Orioles OF Ball State University 22 Matt Ginter Chicago White Sox
Mississippi State University 23 Keith Reed Baltimore Orioles OF Providence College 24 Kurt Ainsworth San Francisco Giants Louisiana State University 25 Mike
MacDougal Kansas City Royals Wake Forest University 26 Ben Christensen Chicago Cubs Wichita State University 27 David Walling New York Yankees University of
Arkansas 28 Gerik Baxter San Diego Padres Edmonds Woodway HS (Edmonds, Washington) 29 Omar Ortíz San Diego Padres University of Texas - Pan American 30 Chance
Caple St. Louis Cardinals Texas A&M University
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
1999 Major League Baseball draft
Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring,
Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe
Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University
of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern
California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett
Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds
Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor
University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville,
</item 4>

<item 5>
Lee Smith (baseball)
A native of Jamestown in Bienville Parish in north Louisiana, Smith was scouted by Buck O'Neil and drafted by the Cubs in the 1975 MLB Draft. Smith was an
intimidating figure on the pitcher's mound at 6 feet, 6 inches (1.98 m) and 265 pounds (120 kg) with a 95-mile per hour (150 km/h) fastball. In , Smith set a
National League (NL) record with 47 saves for the St. Louis Cardinals, and was runner-up for the league's Cy Young Award; it was the second of three times he
led the NL in saves, and he later led the American League (AL) once while with the Baltimore Orioles in . He also set the major league career record for games
finished (802), and his 1,022 career games pitched were the third-most in history when he retired; he still holds the team records for career saves for the Cubs
(180), and he also held the Cardinals record (160) until 2006.
</item 5>

<item 6>
Major League Baseball draft
While many NHL, NBA, and NFL draftees will eventually reach their respective leagues, the vast majority of players selected in the first - year player draft
will never play in a single MLB game, including many first - rounders. For example, only 31 of 52 first - round draft picks in the 1997 draft eventually made a
big - league appearance, and only 13 of those 31 appeared in more than 100 games as of 2009. In 1997's sixth round, only five of the 30 players selected
eventually made a big league appearance, and only two of those five (Tim Hudson and Matt Wise) played more than 40 innings in the majors. Further illustrating
the unpredictability of the draft's middle and later rounds, none of the 30 players selected in the 18th round ever reached the major leagues, but the 19th
round eventually produced an all - star and World Series MVP, David Eckstein.
</item 6>

<item 7>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 7>

<item 8>
Tim Costo
Costo was a first round draft pick (8th overall) in the 1990 Amateur Draft. He was drafted by the Cleveland Indians. He had a nine-year minor League career, in
the farm system for the Indians, the Cincinnati Reds, the St. Louis Cardinals, and the Toronto Blue Jays. He lives in Chattanooga, Tennessee where he is the
Head Baseball coach at The McCallie School.
</item 8>

<item 9>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 9>

<item 10>
Jim Ricca
James Emanuel "Big Jim" Ricca (October 8, 1927 – February 11, 2007) was a professional American football defensive tackle and guard for six seasons in the
National Football League for the Washington Redskins, Philadelphia Eagles and Detroit Lions.
</item 10>
=== END ITEM id=d337bb4feba3f2d1 ===
