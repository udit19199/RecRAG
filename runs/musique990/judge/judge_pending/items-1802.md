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

=== ITEM id=82214525d6d39fba ===
Gold sentences and facts:
Sentence 0: Aleksandar "Saša" Petrović (14 January 1929 – 20 August 1994) was a French-born acclaimed Serbian and Yugoslav film director who was one of the leading European directors in the 1960s and one of the major figures of the Yugoslav Black Wave. Two of his films were nominated for the Academy Award for Best Foreign Language Film: "Three" in 1966 and "I Even Met Happy Gypsies" ("Feather Gatherers") in 1967. The latter (original title "Skupljaci perja") was the first movie that presented the existence of Gypsies in society and everyday life; it was also the first full-feature film where Gypsies spoke their own language, Roma. Most roles were interpreted by real Gypsies; this was their movie. "As a child, I observed them and saw in these people faith and irrationality," said Petrović "I Even Met Happy Gypsies" won the FIPRESCI Prize and the Grand Prize of the Jury at the Cannes Film Festival; it also received a nomination for a Golden Globe. In 1967 Petrović was a member of the jury at the 17th Berlin International Film Festival.
  Fact 0.0: Aleksandar 'Saša' Petrović was born on 14 January 1929.
  Fact 0.1: Aleksandar 'Saša' Petrović died on 20 August 1994.
  Fact 0.2: Aleksandar 'Saša' Petrović was French-born.
  Fact 0.3: Aleksandar 'Saša' Petrović was an acclaimed Serbian and Yugoslav film director.
  Fact 0.4: Aleksandar 'Saša' Petrović was one of the leading European directors in the 1960s.
  Fact 0.5: Aleksandar 'Saša' Petrović was one of the major figures of the Yugoslav Black Wave.
  Fact 0.6: Two of Aleksandar 'Saša' Petrović's films were nominated for the Academy Award for Best Foreign Language Film.
  Fact 0.7: The film 'Three' was nominated for the Academy Award for Best Foreign Language Film in 1966.
  Fact 0.8: The film 'I Even Met Happy Gypsies' ('Feather Gatherers') was nominated for the Academy Award for Best Foreign Language Film in 1967.
  Fact 0.9: The original title of 'I Even Met Happy Gypsies' is 'Skupljaci perja'.
  Fact 0.10: 'I Even Met Happy Gypsies' was the first movie that presented the existence of Gypsies in society and everyday life.
  Fact 0.11: 'I Even Met Happy Gypsies' was the first full-feature film where Gypsies spoke their own language, Roma.
  Fact 0.12: Most roles in 'I Even Met Happy Gypsies' were interpreted by real Gypsies.
  Fact 0.13: 'I Even Met Happy Gypsies' was the Gypsies' own movie.
  Fact 0.14: Petrović said: 'As a child, I observed them and saw in these people faith and irrationality.'
  Fact 0.15: 'I Even Met Happy Gypsies' won the FIPRESCI Prize.
  Fact 0.16: 'I Even Met Happy Gypsies' won the Grand Prize of the Jury at the Cannes Film Festival.
  Fact 0.17: 'I Even Met Happy Gypsies' received a nomination for a Golden Globe.
  Fact 0.18: In 1967, Aleksandar 'Saša' Petrović was a member of the jury at the 17th Berlin International Film Festival.
Sentence 1: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 1.0: Serbian is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 1.1: Serbian is the official language of Serbia.
  Fact 1.2: Serbian is co-official in the territory of Kosovo.
  Fact 1.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 1.4: Serbian is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population.
  Fact 1.5: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
Sentence 2: Group Portrait with a Lady () is a 1977 German-French drama film directed by Aleksandar Petrović. It was entered into the 1977 Cannes Film Festival. It is based on the novel of the same name.
  Fact 2.0: Group Portrait with a Lady is a 1977 German-French drama film.
  Fact 2.1: Group Portrait with a Lady was directed by Aleksandar Petrović.
  Fact 2.2: Group Portrait with a Lady was entered into the 1977 Cannes Film Festival.
  Fact 2.3: Group Portrait with a Lady is based on the novel of the same name.
Sentence 3: Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations (Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
  Fact 3.0: The Federal Republic of Yugoslavia was formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002.
  Fact 3.1: Due to a UN ban, the Federal Republic of Yugoslavia was allowed to compete as Independent Olympic Participants at the 1992 Summer Olympics.
  Fact 3.2: The Federal Republic of Yugoslavia was not allowed to compete at the 1994 Winter Olympics.
  Fact 3.3: Croatia and Slovenia began to compete as independent teams at the Olympics starting at the 1992 Winter Games.
  Fact 3.4: Bosnia and Herzegovina began to compete as an independent team at the 1992 Summer Games.
  Fact 3.5: As of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently.
  Fact 3.6: Kosovo, a former autonomous province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.

Retrieved items:
<item 1>
Australia at the 2018 Commonwealth Games
Being the host nation, Australia sent a contingent of 474 athletes, participating in all of the 18 sports staged. Though only 469 competed. This was the highest
number of athletes to represent Australia in a Commonwealth Games ever, eclipsing their previous record of 417 athletes at the 2014 Glasgow Commonwealth Games.
Hockey athlete Mark Knowles was the country's flag bearer during the opening ceremony.
</item 1>

<item 2>
List of IIHF World Championship medalists
As of 2016, 81 tournaments have been staged. From 1920 to 1930, the Winter Olympic Games Ice Hockey Tournaments held counted as the World Championships and no
tournaments in between were held. No championships were held from 1940 to 1946 due to World War II, nor during the Olympic years 1980, 1984 and 1988. Ten
nations have won a gold medal at the World Championships and a total of fourteen have won medals. Canada has won 48 medals, the most of any nation. The Soviet
Union, which began competing in 1954 and last competed in 1991, captured a medal in every tournament they entered. In winning the 2006 World Championships,
Sweden became the first nation in sports history to win an Olympic gold as well as a separate World Championship in the same season.
</item 2>

<item 3>
Moldova at the 1996 Summer Olympics
Moldova competed in the Summer Olympic Games as an independent nation for the first time at the 1996 Summer Olympics in Atlanta, United States. Previously,
Moldovan athletes competed for the Unified Team at the 1992 Winter Olympics.
</item 3>

<item 4>
Kazakhstan at the Olympics
Kazakhstan first participated at the Olympic Games as an independent nation in 1994, and has sent athletes to compete in every Games since then. Prior to the
dissolution of the Soviet Union, Kazakh athletes competed as part of the Soviet Union at the Olympics, and were also part of the Unified Team in 1992.
</item 4>

<item 5>
Zimbabwe at the Olympics
Zimbabwe participated for the first time at the Olympic Games under its current name in 1980, and has sent athletes to compete in every Summer Olympic Games
since then. Previously, it competed at the Games under the name Rhodesia in 1928, 1960 and 1964. The 2014 Winter Olympics in Sochi marked Zimbabwe's first
participation at the Winter Olympic Games, with Oskar Hauser, the Austrian born Zimbabwean, participating in the biathlon.
</item 5>

<item 6>
2004 Summer Olympics
The Games saw 10,625 athletes compete, some 600 more than expected, accompanied by 5,501 team officials from 201 countries. There were 301 medal events in 28
different sports. Athens 2004 marked the first time since the 1996 Summer Olympics that all countries with a National Olympic Committee were in attendance. 2004
also marked the return of the Olympic Games to the city where they began. Having previously hosted the Olympics in 1896, Athens became one of only four cities
to have hosted the Summer Olympic Games on two separate occasions at the time (together with Paris, London and Los Angeles
</item 6>

<item 7>
Baseball at the 1984 Summer Olympics
Baseball at the 1984 Summer Olympics was a demonstration sport. Although single exhibition games had been played in conjunction with five previous Olympics, it
was the first time that the sport was officially included in the program, and also the first time that the sport was played in Olympics held in the United
States. Eight teams competed in Los Angeles, California in the tournament. Games were held at Dodger Stadium. Cuba, after winning the gold medal at the 1983 Pan
American Games, was to participate, but did not as a result of the Soviet-led boycott.
</item 7>

<item 8>
Jamaica at the 1980 Summer Olympics
Jamaica competed at the 1980 Summer Olympics in Moscow, USSR. 18 competitors, 11 men and 7 women, took part in 15 events in 2 sports. The Russian alphabet and
Japan's participation in the American-led boycott of the games placed it last before the host nation in the Parade of Nations.
</item 8>

<item 9>
United States men's national basketball team
1982) Bronze: (1974, 1990, 1998, 2006) FIBA AmeriCup Appearances 9 Medals Gold: (1992, 1993, 1997, 1999, 2003, 2007, 2017) Silver: (1989) Uniforms Home
Alternate Away First international United States 2 -- 0 Spain (forfeit) Berlin, Germany -- August 7, 1936 Biggest win United States 156 -- 73 Nigeria London,
United Kingdom -- August 2, 2012 Biggest defeat United States 37 -- 62 Soviet Union Santiago, Chile -- January 28, 1959
</item 9>

<item 10>
1980 Summer Olympics boycott
The 1980 Summer Olympics boycott was one part of a number of actions initiated by the United States to protest the Soviet invasion of Afghanistan. The Soviet
Union, which hosted the 1980 Summer Olympics, and other countries would later boycott the 1984 Summer Olympics in Los Angeles.
</item 10>

<item 11>
Athletics at the 1908 Summer Olympics – Men's 3 miles team race
The men's 3 miles team race was a unique event featured only at the 1908 Summer Olympics in London. In the team race, each competing nation sent five athletes.
For each heat, the top three athletes from each nation had their placings counted as part of the team score, though good performances by the other two could
also help the team by worsening the scores of other teams. Team scores were arrived at by adding the rankings of the top three runners from the team, with low
scores being desirable. Thus, a team that took the first three places in a heat would receive 1+2+3=6 points, the best possible score.
</item 11>

<item 12>
Estonia
Sport plays an important role in Estonian culture. After declaring independence from Russia in 1918, Estonia first competed as a nation at the 1920 Summer
Olympics, although the National Olympic Committee was established in 1923. Estonian athletes took part of the Olympic Games until the country was annexed by the
Soviet Union in 1940. The 1980 Summer Olympics Sailing regatta was held in the capital city Tallinn. After regaining independence in 1991, Estonia has
participated in all Olympics. Estonia has won most of its medals in athletics, weightlifting, wrestling and cross-country skiing. Estonia has had very good
success at the Olympic games given the country's small population. Estonia's best results were being ranked 13th in the medal table at the 1936 Summer Olympics,
and 12th at the 2006 Winter Olympics.
</item 12>

<item 13>
1952 Winter Olympics
Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games
for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not
participate in the 1952 Games.
</item 13>

<item 14>
Lacrosse at the 1932 Summer Olympics
Lacrosse was a demonstration sport at the 1932 Summer Olympics in Los Angeles. Teams from Canada and the United States played three games, with the team from
the United States winning the series 2 games to 1. Games were played in the new Los Angeles Memorial Coliseum in front of large crowds.
</item 14>

<item 15>
Olympic Games ceremony
Each country's delegation is led by a sign with the name of their country and by their nation's flag. Traditionally, Greece always enters first and leads the
parade because of its historical status as the progenitor of the Olympics, and the host nation enters last. All other participating teams enter after Greece and
before the host nation, in order according to a language selected by the organizing committee for those games, which is usually the dominant language in the
area of the host city. Announcers announce each country's name in English, French and the dominant language of the area of the host city, if neither English nor
French is the dominant language.
</item 15>

<item 16>
Albania at the Olympics
Albania first participated at the Summer Olympic Games in 1972. They missed the next four games, two of them due to the 1980 and 1984 boycotts, but returned for
the 1992 games in Barcelona. They have appeared in all games since then. They made their Winter Olympic Games debut in 2006. Albania normally competes in events
that include swimming, athletics, weightlifting, shooting and wrestling. The country has not yet won an Olympic medal, and along with Bosnia and Herzegovina, it
is the only European non-microstate without an Olympic medal. They have been represented by the Albanian National Olympic Committee since 1972.
</item 16>

<item 17>
Yugoslavia at the Olympics
Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to
compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations
(Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer
Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous
province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
</item 17>

<item 18>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 18>

<item 19>
North Korea at the Olympics
North Korea (Democratic People's Republic of Korea) first participated at the Olympic Games in 1964, appearing only in the Winter Olympic Games that year. Eight
years later in 1972, the nation first participated at the Summer Olympic Games. Since then, the nation has appeared in every Summer Games, except when North
Korea joined the Soviet - led boycott of the 1984 Summer Olympics, and when they boycotted the 1988 Games in Seoul, South Korea.
</item 19>

<item 20>
Figure skating
The ISU was founded in 1892. The first European Championships were held in 1891, and the first World Championships were held in 1896 and won by Gilbert Fuchs.
Only men competed in these events. In 1902, a woman, Madge Syers, entered the World competition for the first time, finishing second. The ISU quickly banned
women from competing against men, but established a separate competition for ``ladies ''in 1906. Pair skating was introduced at the 1908 World Championships,
where the title was won by Anna Hübler / Heinrich Burger. Figure skating's Olympic debut came at the 1908 Summer Olympics -- it was the first winter sport
introduced to the Olympics.
</item 20>
=== END ITEM id=82214525d6d39fba ===

=== ITEM id=5d641cd5cb0e87de ===
Gold sentences and facts:
Sentence 0: ``Niagara ''The Office episode Episode no. Season 6 Episode 4 / 5 Directed by Paul Feig Written by Greg Daniels Mindy Kaling Production code 604 / 605 Original air date October 8, 2009 Running time 44 minutes Guest appearance (s) Linda Purl as Helene Beesly Anna Camp as Penny Beesly Kelen Coleman as Isabel Poreba Tug Coker as Pete Halpert Michelle Gunn as the hotel receptionist Rick Overton as William Beesly Robert Pine as Gerald Halpert Blake Robbins as Tom Halpert Bobby Ray Shafer as Bob Vance Perry Smith as Betsy Halpert Peggy Stewart as Sylvia Episode chronology ← Previous`` The Promotion'' Next → ``Mafia ''The Office (U.S. season 6) List of The Office (U.S. TV series) episodes
  Fact 0.0: 'Niagara' is an episode of The Office.
  Fact 0.1: 'Niagara' is Season 6 Episode 4 / 5 of The Office.
  Fact 0.2: 'Niagara' was directed by Paul Feig.
  Fact 0.3: 'Niagara' was written by Greg Daniels and Mindy Kaling.
  Fact 0.4: 'Niagara' has production code 604 / 605.
  Fact 0.5: 'Niagara' originally aired October 8, 2009.
  Fact 0.6: 'Niagara' has a running time of 44 minutes.
  Fact 0.7: Linda Purl guest-starred as Helene Beesly in 'Niagara'.
  Fact 0.8: Anna Camp guest-starred as Penny Beesly in 'Niagara'.
  Fact 0.9: Kelen Coleman guest-starred as Isabel Poreba in 'Niagara'.
  Fact 0.10: Tug Coker guest-starred as Pete Halpert in 'Niagara'.
  Fact 0.11: Michelle Gunn guest-starred as the hotel receptionist in 'Niagara'.
  Fact 0.12: Rick Overton guest-starred as William Beesly in 'Niagara'.
  Fact 0.13: Robert Pine guest-starred as Gerald Halpert in 'Niagara'.
  Fact 0.14: Blake Robbins guest-starred as Tom Halpert in 'Niagara'.
  Fact 0.15: Bobby Ray Shafer guest-starred as Bob Vance in 'Niagara'.
  Fact 0.16: Perry Smith guest-starred as Betsy Halpert in 'Niagara'.
  Fact 0.17: Peggy Stewart guest-starred as Sylvia in 'Niagara'.
  Fact 0.18: The episode before 'Niagara' is 'The Promotion'.
  Fact 0.19: The episode after 'Niagara' is 'Mafia'.
  Fact 0.20: 'Niagara' is part of The Office (U.S. season 6).
  Fact 0.21: 'Niagara' is listed in the List of The Office (U.S. TV series) episodes.
Sentence 1: The ``will they or wo n't they ''tension between Jim and Pam is a strong storyline in the early episodes of The Office, encompassing much of Seasons 1 to 3. In the opener of Season 4, the two characters are revealed to be dating, and as such, other character romances, such as the romance between fellow co-workers Dwight Schrute and Angela Martin, begin to move more toward the forefront of episodes. In Season 6, Jim and Pam are married in the season's 4th and 5th episodes (hour long), a feat considered noteworthy by many television critics, as bringing together the two lead love interests in a television series is often thought to be a risky venture. Their child is born in the second half of the season, during another hour long,`` The Delivery''. Pam and Jim's second child is born during season 8. In season 9, their marriage becomes strained when Jim takes up a second job in Philadelphia. They ultimately decide to leave Dunder Mifflin together so Jim can pursue his dream job.
  Fact 1.0: The 'will they or won't they' tension between Jim and Pam is a strong storyline in the early episodes of The Office.
  Fact 1.1: The Jim and Pam storyline encompasses much of Seasons 1 to 3.
  Fact 1.2: In the opener of Season 4, Jim and Pam are revealed to be dating.
  Fact 1.3: As a result, other character romances, such as the romance between Dwight Schrute and Angela Martin, move more toward the forefront of episodes.
  Fact 1.4: Dwight Schrute and Angela Martin are fellow co-workers.
  Fact 1.5: In Season 6, Jim and Pam are married in the season's 4th and 5th episodes, which are hour long.
  Fact 1.6: Bringing together the two lead love interests in a television series is considered noteworthy by many television critics.
  Fact 1.7: Bringing together the two lead love interests in a television series is often thought to be a risky venture.
  Fact 1.8: Jim and Pam's child is born in the second half of Season 6.
  Fact 1.9: Jim and Pam's child is born during another hour-long episode, 'The Delivery'.
  Fact 1.10: Pam and Jim's second child is born during season 8.
  Fact 1.11: In season 9, Jim takes up a second job in Philadelphia.
  Fact 1.12: In season 9, Jim and Pam's marriage becomes strained.
  Fact 1.13: Jim and Pam ultimately decide to leave Dunder Mifflin together.
  Fact 1.14: Jim and Pam decide to leave Dunder Mifflin so Jim can pursue his dream job.

Retrieved items:
<item 1>
Pam Beesly
The ``will they or wo n't they ''tension between Jim and Pam is a strong storyline in the early episodes of The Office, encompassing much of Seasons 1 to 3. In
the opener of Season 4, the two characters are revealed to be dating, and as such, other character romances, such as the romance between fellow co-workers
Dwight Schrute and Angela Martin, begin to move more toward the forefront of episodes. In Season 6, Jim and Pam are married in the season's 4th and 5th episodes
(hour long), a feat considered noteworthy by many television critics, as bringing together the two lead love interests in a television series is often thought
to be a risky venture. Their child is born in the second half of the season, during another hour long,`` The Delivery''. Pam and Jim's second child is born
during season 8. In season 9, their marriage becomes strained when Jim takes up a second job in Philadelphia. They ultimately decide to leave Dunder Mifflin
together so Jim can pursue his dream job.
</item 1>

<item 2>
Pam Beesly
Pam participates in an art show, but few people attend. Her co-worker, Oscar, brings his partner along who, not knowing that Pam is standing behind him,
criticizes her work by proclaiming that ``real art requires courage. ''Oscar then goes on to say that courage is n't one of Pam's strong points. Affected by
this statement, Pam tells the documentary crew that she is going to be more honest, culminating in a dramatic coal walk during the next - to - last episode of
the season,`` Beach Games'', and a seemingly sincere speech to Jim in front of the entire office about their relationship. Michael also comes to the art show
and reveals his erratically kind heart and loyalty by buying, framing and hanging Pam's drawing of the Dunder Mifflin building in the office. In the season
finale, ``The Job, ''she leaves a friendly note in Jim's briefcase and an old memento depicting the 'gold medal' yogurt lid from the Office Olympics, which he
sees during an interview for a job at Corporate in New York City.
</item 2>

<item 3>
The Office (American TV series)
Jim and Pam marry and have a baby named Cecelia Marie Halpert. Meanwhile, Andy and Erin develop mutual interest in one another, but find their inherent
awkwardness inhibits his attempts to ask her out on a date. Rumors of bankruptcy begin to surround Dunder Mifflin, and by Christmas, Wallace announces to the
branch that Dunder Mifflin has accepted a buyout from Sabre Corporation, a printer company. While Wallace and other executives are let go, the Scranton office
survives due to its relative success within the company, and Michael Scott is now the highest level employee at Dunder Mifflin.  In the season finale, Dwight
buys the office park. Michael agrees to make an announcement to the press regarding a case of faulty printers. When Jo Bennet, Sabre CEO, asks how she can repay
him, Michael responds that she could bring Holly back to the Scranton branch.
</item 3>

<item 4>
Pam Beesly
Season three marks a turning point for Pam's character: she gains self - confidence and appears less passive and more self - assured as the season progresses.
In ``Gay Witch Hunt, ''the season's opener, it is revealed that Pam got cold feet before her wedding and did not marry Roy after all, and that Jim transferred
to a different Dunder Mifflin branch, in Stamford, shortly after Pam rejected him a second time, after their kiss. Pam moves into her own apartment, begins
taking art classes, a pursuit that Roy had previously dismissed as a waste of time, and buys a new car, a blue Toyota Yaris. Jim returns to Scranton later on as
a result of`` The Merger'', and brings along a female co-worker, Karen Filippelli, whom he begins dating. Jim and Pam appeared to have ended all communication
after Jim transfers to the Stamford branch (aside from an episode in which Jim accidentally calls Pam at the end of the work day), and their episodes together
following the branch merge are tense, despite both admitting to still harboring feelings for the other during the presence of the documentary cameras.
</item 4>

<item 5>
Pam Beesly
In the Season 5 premiere, ``Weight Loss '', Pam begins her three - month course at the Pratt Institute. In this episode, Jim proposes in the pouring rain at a
rest stop, saying that he`` ca n't wait''. In ``Business Trip '', Pam learns that she is failing one of her classes and will have to remain in New York another
three months to retake it. Although Jim is supportive and tells her he will wait for her to come back`` the right way'', she ultimately makes the decision to
return home, saying that she realized she hated graphic design and missed Scranton. A deleted scene for the episode shows Jim looking through Pam's graphic
design projects, which he thinks are ``cool '', as well as a notebook filled with pencil sketches, which he finds a lot more impressive than her graphic design
projects, implying her talents lie in hand - drawn works. In`` Two Weeks'', Pam agrees to become Michael's first saleswoman in his not - yet - established
company, The Michael Scott Paper Co., as a supportive Jim looks on.
</item 5>

<item 6>
Pam Beesly
Jim and Pam marry early in the season, at Niagara Falls, during the highly anticipated, hour long episode, ``Niagara ''. The ending of the episode, in which
their co-workers dance down the aisle, is an imitation of a viral YouTube video -- JK Wedding Entrance Dance. Following the wedding, a multi-episode story arc
begins in which it is revealed that Michael hooked up with Pam's mother the night of the wedding. The two break up during`` Double Date'', an episode that ends
with Pam slapping Michael in response to his actions.
</item 6>

<item 7>
Jim Halpert
In ``The Merger '', Jim's and Pam's reunion is awkward. Pam is overjoyed, but Jim is clearly uncomfortable. He lets Pam know that he is seeing someone, and
gradually Karen is introduced as his girlfriend. As Jim settles back in at Scranton, he uses his promotion as an excuse to avoid his old interactions and pranks
with Pam, claiming that pulling pranks is not appropriate for his position. However, in time, Jim does return to his old ways, especially targeting Andy
Bernard, a Stamford transfer, and Dwight.
</item 7>

<item 8>
Jim Halpert
His character serves as the intelligent, mild - mannered straight man role to Michael, although it is also defined by a rivalrous pranking on fellow salesman
Dwight Schrute and a romantic interest in receptionist Pam Beesly, whom he begins dating in the fourth season, marries in the sixth, and has children with in
the sixth and eighth.
</item 8>

<item 9>
Pam Beesly
While he is asked how he`` would function here in New York'', Jim is shown to have his mind back in Scranton, still distracted by the thought of Pam. Jim
withdraws his name from consideration and drives back to the office, where he interrupts a talking head Pam is doing for the documentary crew by asking her out
for dinner. She happily accepts, visibly moved, abandoning a train of thought about how she would be fine if Jim got the job and never came back to Scranton.
Karen quits soon after, becoming the regional manager at Dunder Mifflin's Utica branch.
</item 9>

<item 10>
Pam Beesly
When David Wallace makes an offer to buy the company Michael negotiates in order to get their jobs at Dunder Mifflin back instead, including adding Pam to the
sales team. In ``Company Picnic '', Pam, after dominating the company volleyball tournament, injures her ankle during a game and is taken to the hospital
against her wishes. At the hospital, the camera crew is stationed outside an exam room while a doctor updates Jim and Pam on her condition. There is no audio as
the camera shows Jim and Pam embrace, looking shocked and ecstatic. It is implied that she is pregnant and is confirmed in the Season 6 premiere,`` Gossip''.
</item 10>
=== END ITEM id=5d641cd5cb0e87de ===

=== ITEM id=fd3cb714d3c74297 ===
Gold sentences and facts:
Sentence 0: Tamara Leitner (born July 3, 1972 in San Diego, California) is an investigative TV reporter and former reality television contestant.
  Fact 0.0: Tamara Leitner was born July 3, 1972 in San Diego, California.
  Fact 0.1: Tamara Leitner is an investigative TV reporter.
  Fact 0.2: Tamara Leitner is a former reality television contestant.
Sentence 1: As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400 people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9 people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino, 2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai). 0.5% Pacific Islander (0.2% Guamanian, 0.1% Samoan, 0.1% Native Hawaiian), 12.3% from other races, and 5.1% from two or more races. The ethnic makeup of the city was 28.8% Hispanic or Latino (of any race); 24.9% of the total population were Mexican American, and 0.6% were Puerto Rican.
  Fact 1.0: The Census of 2010 counted 1,307,402 people living in the city of San Diego.
  Fact 1.1: San Diego's 2010 population represents an increase of just under 7% from 2000.
  Fact 1.2: San Diego had 1,223,400 people in 2000.
  Fact 1.3: San Diego had 450,691 households in 2000.
  Fact 1.4: San Diego had 271,315 families in 2000.
  Fact 1.5: The estimated city population of San Diego in 2009 was 1,306,300.
  Fact 1.6: The population density of San Diego was 3,771.9 people per square mile (1,456.4/km2).
  Fact 1.7: The racial makeup of San Diego was 45.1% White.
  Fact 1.8: The racial makeup of San Diego was 6.7% African American.
  Fact 1.9: The racial makeup of San Diego was 0.6% Native American.
  Fact 1.10: The racial makeup of San Diego was 15.9% Asian.
  Fact 1.11: Of San Diego's population, 5.9% were Filipino.
  Fact 1.12: Of San Diego's population, 2.7% were Chinese.
  Fact 1.13: Of San Diego's population, 2.5% were Vietnamese.
  Fact 1.14: Of San Diego's population, 1.3% were Indian.
  Fact 1.15: Of San Diego's population, 1.0% were Korean.
  Fact 1.16: Of San Diego's population, 0.7% were Japanese.
  Fact 1.17: Of San Diego's population, 0.4% were Laotian.
  Fact 1.18: Of San Diego's population, 0.3% were Cambodian.
  Fact 1.19: Of San Diego's population, 0.1% were Thai.
  Fact 1.20: The racial makeup of San Diego was 0.5% Pacific Islander.
  Fact 1.21: Of San Diego's population, 0.2% were Guamanian.
  Fact 1.22: Of San Diego's population, 0.1% were Samoan.
  Fact 1.23: Of San Diego's population, 0.1% were Native Hawaiian.
  Fact 1.24: The racial makeup of San Diego was 12.3% from other races.
  Fact 1.25: The racial makeup of San Diego was 5.1% from two or more races.
  Fact 1.26: The ethnic makeup of San Diego was 28.8% Hispanic or Latino (of any race).
  Fact 1.27: Of San Diego's population, 24.9% were Mexican American.
  Fact 1.28: Of San Diego's population, 0.6% were Puerto Rican.

Retrieved items:
<item 1>
Tom Liner
Tom Liner (born November 27, 1970, in Redwood City, California) is a former U.S. soccer goalkeeper who currently coaches the Foothill College men’s soccer team.
He played two seasons in Major League Soccer with the San Jose Clash as well as in the USISL and lower Austrian divisions.
</item 1>

<item 2>
Browns Valley, Minnesota
As of the census of 2000, there were 690 people, 285 households, and 171 families residing in the city.  The population density was 878.5 people per square mile
(337.2/km²).  There were 317 housing units at an average density of 403.6 per square mile (154.9/km²).  The racial makeup of the city was 82.61% White, 15.80%
Native American, 0.43% Asian, 0.14% Pacific Islander, 0.14% from other races, and 0.87% from two or more races. Hispanic or Latino of any race were 1.74% of the
population.
</item 2>

<item 3>
Onamia, Minnesota
As of the census of 2010, there were 878 people, 349 households, and 167 families residing in the city. The population density was 914.6 inhabitants per square
mile (353.1/km2). There were 398 housing units at an average density of 414.6 per square mile (160.1/km2). The racial makeup of the city was 83.0% White, 2.3%
African American, 9.9% Native American, 0.7% Asian, 0.3% from other races, and 3.8% from two or more races. Hispanic or Latino of any race were 1.7% of the
population.
</item 3>

<item 4>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 4>

<item 5>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 5>

<item 6>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 6>

<item 7>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 7>

<item 8>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 8>

<item 9>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 9>

<item 10>
Melbourne
After a trend of declining population density since World War II, the city has seen increased density in the inner and western suburbs, aided in part by
Victorian Government planning, such as Postcode 3000 and Melbourne 2030 which have aimed to curtail urban sprawl. According to the Australian Bureau of
Statistics as of June 2013, inner city Melbourne had the highest population density with 12,400 people per km2. Surrounding inner city suburbs experienced an
increase in population density between 2012 and 2013; Carlton (9,000 people per km2) and Fitzroy (7,900).
</item 10>
=== END ITEM id=fd3cb714d3c74297 ===
