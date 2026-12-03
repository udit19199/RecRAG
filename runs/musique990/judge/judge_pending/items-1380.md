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

=== ITEM id=2e4b7b1ded9b34af ===
Gold sentences and facts:
Sentence 0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 0.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 0.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 0.2: Myanmar lies along the Indian and Eurasian Plates, to the southeast of the Himalayas.
  Fact 0.3: To Myanmar's west is the Bay of Bengal.
  Fact 0.4: To Myanmar's south is the Andaman Sea.
  Fact 0.5: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 1: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to protect them from an invasion by the Siamese army in 1827.
  Fact 1.0: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos.
  Fact 1.1: Many Laotians believe That Dam is inhabited by a seven-headed nāga.
  Fact 1.2: The seven-headed nāga tried to protect Laotians from an invasion by the Siamese army in 1827.
Sentence 2: For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military rule.
  Fact 2.0: For most of its independent years, Myanmar has been engrossed in rampant ethnic strife.
  Fact 2.1: Burma's myriad ethnic groups have been involved in one of the world's longest-running ongoing civil wars.
  Fact 2.2: During this time, the United Nations and several other organisations have reported consistent and systematic human rights violations in Myanmar.
  Fact 2.3: In 2011, the military junta was officially dissolved following a 2010 general election.
  Fact 2.4: In 2011, a nominally civilian government was installed in Myanmar.
  Fact 2.5: While former military leaders still wield enormous power in Myanmar, Burmese Military have taken steps toward relinquishing control of the government.
  Fact 2.6: The release of Aung San Suu Kyi and political prisoners has improved Myanmar's human rights record and foreign relations.
  Fact 2.7: The release of Aung San Suu Kyi and political prisoners has led to the easing of trade and other economic sanctions.
  Fact 2.8: There is continuing criticism of the Myanmar government's treatment of the Muslim Rohingya minority.
  Fact 2.9: There is continuing criticism of the Myanmar government's poor response to the religious clashes.
  Fact 2.10: In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses.
  Fact 2.11: The 2015 election ended military rule in Myanmar.
Sentence 3: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 3.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 3.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 3.2: Thailand decided to participate in qualification despite having automatically qualified for the final tournament.

Retrieved items:
<item 1>
FC Barcelona
There is often a fierce rivalry between the two strongest teams in a national league, and this is particularly the case in La Liga, where the game between
Barcelona and Real Madrid is known as El Clásico. From the start of national competitions the clubs were seen as representatives of two rival regions in Spain:
Catalonia and Castile, as well as of the two cities. The rivalry reflects what many regard as the political and cultural tensions felt between Catalans and the
Castilians, seen by one author as a re-enactment of the Spanish Civil War.
</item 1>

<item 2>
1972 Federation Cup (tennis)
The 1972 Federation Cup was the tenth edition of the most important competition between national teams in women's tennis. 31 nations participated in the
tournament, which was held at Ellis Park in Johannesburg, South Africa from 20–25 March. South Africa defeated Great Britain in the final, in what was the first
final not featuring United States or Australia, giving South Africa their first title. South Africa became the first team other than United States or Australia
to win the Fed Cup.
</item 2>

<item 3>
Nanjing
As a major Chinese city, Nanjing is home to many professional sports teams. Jiangsu Sainty, the football club currently staying in Chinese Super League, is a
long-term tenant of Nanjing Olympic Sports Center. Jiangsu Nangang Basketball Club is a competitive team which has long been one of the major clubs fighting for
the title in China top level league, CBA. Jiangsu Volleyball men and women teams are also traditionally considered as at top level in China volleyball league.
</item 3>

<item 4>
2018 FIFA World Cup
The 2018 FIFA World Cup will be the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is scheduled to take place in Russia from 14 June to 15 July 2018, after the country was awarded the hosting rights on 2 December 2010.
This will be the first World Cup held in Europe since 2006; all but one of the stadium venues are in European Russia, west of the Ural Mountains to keep travel
time manageable.
</item 4>

<item 5>
Fed Cup
Fed Cup is the premier international team competition in women's tennis, launched in 1963 to celebrate the 50th anniversary of the International Tennis
Federation (ITF). The competition was known as the Federation Cup until 1995. The Fed Cup is the world's largest annual women's international team sports
competition in terms of the number of nations that compete. The current Fed Cup Chairperson is Katrina Adams.
</item 5>

<item 6>
2017 UEFA Super Cup
2017 UEFA Super Cup Match logo Real Madrid Manchester United Date 8 August 2017 (2017 - 08 - 08) Venue Philip II Arena, Skopje Man of the Match Isco (Real
Madrid) Referee Gianluca Rocchi (Italy) Attendance 30,421 Weather Partly cloudy 32 ° C (90 ° F) 48% humidity ← 2016 2018 →
</item 6>

<item 7>
2014 FIFA World Cup knockout stage
In a game dominated by the Belgians, but still goalless through the first 90 minutes thanks to U.S. goalkeeper Tim Howard, U.S. striker Chris Wondolowski missed
a great chance in stoppage time from less than five yards out. Thus, the game went to extra time and Belgium took the lead within two minutes. Romelu Lukaku,
who came off the bench at the start of extra time, crossed from the right into the penalty area, Matt Besler failed to clear the ball, and Kevin De Bruyne shot
low into the far corner from the right of the penalty area. Near the end of extra time first half, De Bruyne's through ball from the right set up Lukaku to
extend the lead with a left footed shot to the net. The United States pulled one back early in extra time second half, when substitute Julian Green volleyed in
Michael Bradley's lobbed pass with his right foot from near the penalty spot. Minutes later, the U.S.
</item 7>

<item 8>
Germans
Since the 2006 FIFA World Cup, the internal and external evaluation of Germany's national image has changed. In the annual Nation Brands Index global survey,
Germany became significantly and repeatedly more highly ranked after the tournament. People in 20 different states assessed the country's reputation in terms of
culture, politics, exports, its people and its attractiveness to tourists, immigrants and investments. Germany has been named the world's second most valued
nation among 50 countries in 2010. Another global opinion poll, for the BBC, revealed that Germany is recognised for the most positive influence in the world in
2010. A majority of 59% have a positive view of the country, while 14% have a negative view.
</item 8>

<item 9>
2018 US Open – Men's Singles
Men's Singles 2018 US Open Champion Novak Djokovic Runner - up Juan Martín del Potro Final score 6 -- 3, 7 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8 WC) Seeds 32
Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 US
Open 2019 →
</item 9>

<item 10>
Crimean War
The Crimean War was a military conflict fought between October 1853 – March 1856 in which Russia lost to an alliance of France, the United Kingdom, the Ottoman
Empire, and Sardinia. The immediate cause involved the rights of Christian minorities in the Holy Land, which was controlled by the Ottoman Empire. The French
promoted the rights of Catholics, while Russia promoted those of the Eastern Orthodox Christians. The longer-term causes involved the decline of the Ottoman
Empire and the unwillingness of the United Kingdom and France to allow Russia to gain territory and power at Ottoman expense. It has widely been noted that the
causes, in one case involving an argument over a key, have never revealed a "greater confusion of purpose", yet led to a war noted for its "notoriously
incompetent international butchery."
</item 10>

<item 11>
1986 FIFA World Cup
The 1986 FIFA World Cup, the 13th FIFA World Cup, was held in Mexico from 31 May to 29 June 1986. The tournament was the second to feature a 24 - team format.
With European nations not allowed to host after the previous World Cup in Spain, Colombia had been originally chosen to host the competition by FIFA but,
largely due to economic reasons, was not able to do so and officially resigned in 1982. Mexico was selected as the new host in May 1983. This was the third FIFA
World Cup tournament in succession that was hosted by a Hispanophonic country, after Spain in 1982, and Argentina in 1978.
</item 11>

<item 12>
2014 Thai League Cup
The Thai League Cup is a knock-out football tournament played in Thai sport. Some games are played as a single match, others are played as two-legged contests.
The 2014 Thai League Cup kicked off on 1 February 2014 with the Bangkok & field regional qualifiers. The Thai League Cup has been readmitted back into Thai
football after a 10-year absence. The Thai League Cup is sponsored by Toyota thus naming it Toyota League Cup. The prize money for this prestigious award is
said to be around 5 million baht and the runners-up will be netting 1 million baht.
</item 12>

<item 13>
United States men's national soccer team
In the 2009 Confederations Cup, they eliminated top - ranked Spain in the semi-finals before losing to Brazil in the final, their only appearance in a final.
The team failed to qualify for the 2018 World Cup, having been eliminated in continental qualifying, ending the streak of consecutive World Cups at seven.
</item 13>

<item 14>
2018 FIFA World Cup
The 2018 FIFA World Cup is the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is currently ongoing in Russia starting from 14 June and will end with the final match on 15 July 2018. The country was awarded the
hosting rights on 2 December 2010.
</item 14>

<item 15>
2017 FIFA Confederations Cup
Russia was announced as the host on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in four
different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third time
the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six winners
of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 15>

<item 16>
List of IIHF World Championship medalists
As of 2016, 81 tournaments have been staged. From 1920 to 1930, the Winter Olympic Games Ice Hockey Tournaments held counted as the World Championships and no
tournaments in between were held. No championships were held from 1940 to 1946 due to World War II, nor during the Olympic years 1980, 1984 and 1988. Ten
nations have won a gold medal at the World Championships and a total of fourteen have won medals. Canada has won 48 medals, the most of any nation. The Soviet
Union, which began competing in 1954 and last competed in 1991, captured a medal in every tournament they entered. In winning the 2006 World Championships,
Sweden became the first nation in sports history to win an Olympic gold as well as a separate World Championship in the same season.
</item 16>

<item 17>
Wales at the FIFA World Cup
The FIFA World Cup is an international association football competition contested by the men's national teams of the members of Fédération Internationale de
Football Association (FIFA), the sport's global governing body. The championship has been contested every four years since the first tournament in 1930, except
in 1942 and 1946, due to World War II. The Wales national football team has entered every World Cup since the 1950 tournament, but to date has only qualified
for one World Cup, in 1958. On that occasion, they reached the quarter - finals before being eliminated by eventual winners Brazil.
</item 17>

<item 18>
East Germany–West Germany football rivalry
With the German reunification a special game between the two former countries was planned for 21 November 1990 in Leipzig but was cancelled after a fatal
shooting of a supporter at a game between FC Sachsen Leipzig and FC Berlin by the police on 3 November. West and East Germany had been drawn against each other
for the qualifying of the 1992 UEFA European Football Championship but the latter was withdrawn because of the German reunification.
</item 18>

<item 19>
United States men's national basketball team
1982) Bronze: (1974, 1990, 1998, 2006) FIBA AmeriCup Appearances 9 Medals Gold: (1992, 1993, 1997, 1999, 2003, 2007, 2017) Silver: (1989) Uniforms Home
Alternate Away First international United States 2 -- 0 Spain (forfeit) Berlin, Germany -- August 7, 1936 Biggest win United States 156 -- 73 Nigeria London,
United Kingdom -- August 2, 2012 Biggest defeat United States 37 -- 62 Soviet Union Santiago, Chile -- January 28, 1959
</item 19>

<item 20>
2018 FIFA World Cup
The 2018 FIFA World Cup will be the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is scheduled to take place in Russia from 14 June to 15 July 2018, after the country was awarded the hosting rights on 2 December 2010.
This will be the first World Cup held in Europe since the 2006 tournament in Germany; all but one of the stadium venues are in European Russia, west of the Ural
Mountains, to keep travel time manageable.
</item 20>

<item 21>
Indo-Pakistani wars and conflicts
The Kashmir issue has been the main cause, whether direct or indirect, of all major conflicts between the two countries with the exception of the Indo -
Pakistani War of 1971 where conflict originated due to turmoil in erstwhile East Pakistan (now Bangladesh).
</item 21>

<item 22>
1998 FIFA World Cup
The tournament was won by host country France, who beat defending champions Brazil 3 -- 0 in the final. France won their first title, becoming the seventh
nation to win a World Cup, and the sixth (after Uruguay, Italy, England, West Germany and Argentina) to win the tournament on home soil. Croatia, Jamaica, Japan
and South Africa made their first appearances in the finals.
</item 22>

<item 23>
NCAA Division I Women's Basketball Tournament
NCAA Division I Women's Basketball Tournament Current season, competition or edition: 2018 NCAA Division I Women's Basketball Tournament Sport Women's
Basketball Founded 1982 No. of teams 64 Country NCAA Division I (USA) Most recent champion (s) South Carolina (1st) Most titles Connecticut (11) TV partner (s)
ESPN, ESPN2, ESPNU, WatchESPN Official website NCAA.com
</item 23>

<item 24>
2018 FIFA World Cup
2018 FIFA World Cup Чемпионат мира по футболу 2018 (Chempionat mira po futbolu 2018) Tournament details Host country Russia Dates 14 June -- 15 July Teams 32
(from 5 confederations) Venue (s) 12 (in 11 host cities) ← 2014 2022 →
</item 24>

<item 25>
2011 Wimbledon Championships
The 2011 Wimbledon Championships was a tennis tournament played on grass courts at the All England Lawn Tennis and Croquet Club in Wimbledon, London in England.
It was the 125th edition of the Wimbledon Championships and were held from 20 June to 3 July 2011. It was the third Grand Slam tennis event of the year and was
part of the ATP World Tour, the WTA Tour, the ITF Junior Tour and the NEC Tour. The championships were organised by the All England Lawn Tennis and Croquet Club
and the International Tennis Federation.
</item 25>

<item 26>
UEFA Euro 2012 Final
The UEFA Euro 2012 Final was a football match that took place on 1 July 2012 at the Olympic Stadium in Kiev, Ukraine, to determine the winner of UEFA Euro 2012.
Spain, who had won Euro 2008, successfully defended their title with a 4–0 win over Italy, becoming the first team to win two consecutive European
Championships, and the first team to win three consecutive major tournaments – Euro 2008, the 2010 World Cup and Euro 2012. It was the greatest margin of
victory in the history of the European Championship finals, and the fourth time that teams who played each other in the group stage played each other again in
the final (1988, 1996 and 2004).
</item 26>

<item 27>
Mali
Although Mali has enjoyed a reasonably good inter-ethnic relationships based on the long history of coexistence, some hereditary servitude and bondage
relationship exist, as well as ethnic tension between settled Songhai and nomadic Tuaregs of the north. Due to a backlash against the northern population after
independence, Mali is now in a situation where both groups complain about discrimination on the part of the other group. This conflict also plays a role in the
continuing Northern Mali conflict where there is a tension between both Tuaregs and the Malian government, and the Tuaregs and radical Islamists who are trying
to establish sharia law.
</item 27>

<item 28>
Hundred Years' War
The Hundred Years' War was a series of conflicts waged from 1337 to 1453 by the House of Plantagenet, rulers of the Kingdom of England, against the House of
Valois, rulers of the Kingdom of France, over the succession to the French throne. Each side drew many allies into the war. It was one of the most notable
conflicts of the Middle Ages, in which five generations of kings from two rival dynasties fought for the throne of the largest kingdom in Western Europe. The
war marked both the height of chivalry and its subsequent decline, and the development of strong national identities in both countries.
</item 28>

<item 29>
Sarawak Stadium
It was built in 1995 for the 1997 FIFA World Youth Championship. The stadium is adjacent to the old stadium, the Sarawak State Stadium (Stadium Negeri) that was
previously used to stage various tournaments and championship.
</item 29>

<item 30>
2026 FIFA World Cup
The FIFA Council went back and forth between 2013 and 2017 on limitations within hosting rotation based on the continental confederations. Originally, it was
set that bids to be host would not be allowed from countries belonging to confederations that hosted the two preceding tournaments. It was temporarily changed
to only prohibit countries belonging to the confederation that hosted the previous World Cup from bidding to host the following tournament, before the rule was
changed back to its prior state of two World Cups. However, the FIFA Council did make an exception to potentially grant eligibility to member associations of
the confederation of the second - to - last host of the FIFA World Cup in the event that none of the received bids fulfill the strict technical and financial
requirements. In March 2017, FIFA president Gianni Infantino confirmed that ``Europe (UEFA) and Asia (AFC) are excluded from the bidding following the selection
of Russia and Qatar in 2018 and 2022 respectively.
</item 30>

<item 31>
2014 FIFA World Cup knockout stage
Minutes later, the U.S. nearly equalised on a set piece routine that saw Clint Dempsey through on goal, but his first touch was too hard and the ball was
corralled by Belgian goalkeeper Thibaut Courtois. Belgium held on for the win, and advanced to the quarter - finals to face Argentina.
</item 31>

<item 32>
2014 FIFA World Cup
In the final, Germany defeated Argentina 1 -- 0 to win the tournament and secure the country's fourth world title, the first after the German reunification in
1990, when as West Germany they also beat Argentina in the World Cup final. Germany became the first European team to win a World Cup staged in the Americas,
and this result marked the third consecutive title won by a European team, after Italy in 2006 and Spain in 2010.
</item 32>

<item 33>
2017 Open Championship
2017 Open Championship Tournament information Dates 20 -- 23 July 2017 Location Southport, England Course (s) Royal Birkdale Golf Club Organized by The R&A Tour
(s) European Tour PGA Tour Japan Golf Tour Statistics Par 70 Length 7,156 yards (6,543 m) Field 156 players, 77 after cut Cut 145 (+ 5) Prize fund US
$10,250,000 €8,935,572 £7,890,000 (est.) Winner's share $1,845,000 €1,608,403 £1,420,000 (est.) Champion Jordan Spieth 268 (− 12) ← 2016 2018 →
</item 33>

<item 34>
South Africa at the Rugby World Cup
South Africa have played at six of the eight Rugby World Cup tournaments, having been unable to compete in the first two tournaments due to a sports boycott
during the apartheid era. Following the end of apartheid, they hosted the 1995 Rugby World Cup and won the tournament, and were champions again at the 2007
tournament in France. With two tournament wins, they are one of the three best performing teams, along with Australia who have also won twice, and New Zealand
with three wins, the only team to do better.
</item 34>

<item 35>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him / her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top - ranked amateur players, professional players were prohibited from participating. This changed with the advent of the open era
in 1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia
Wade in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 35>

<item 36>
World Snooker Championship
The World Snooker Championship is the leading snooker tournament both in terms of prestige and prize money. The first championship was held in 1927 and was won
by Joe Davis. Davis won the first 15 championships before retiring from the event, undefeated, after his 1946 success. In the 1950s snooker went into a period
of decline and the championship was not held after 1952, although an unofficial championship was held until 1957. In 1964 the championship was revived on a
challenge basis and in 1969 the championship became a knock - out event again. Since 1977 it has been played at the Crucible Theatre in Sheffield, England. The
tournament is currently played over 17 days and ends on the first Monday in May. In the modern era (since 1969), the best record is that of Stephen Hendry, who
won the title seven times. Steve Davis and Ray Reardon both won six times while Ronnie O'Sullivan has won five titles. The current champion is Mark Selby, who
has won the tournament three times.
</item 36>

<item 37>
2001 World Men's Handball Championship
The 2001 World Men's Handball Championship took place in France from 23 January to 4 February 2001. It was the 17th edition of the World Championship in team
handball and the hosts won the championship.
</item 37>

<item 38>
2018 Asia Cup
Originally, the tournament was scheduled to be played in India. It was moved to the United Arab Emirates, following ongoing political tensions between India and
Pakistan.
</item 38>

<item 39>
Ice hockey at the 2018 Winter Olympics – Women's tournament
2018 Winter Olympics Tournament details Host country South Korea Dates 10 -- 22 February Teams 8 Venue (s) 2 (in 1 host city) Final positions Champions United
States (2nd title) Runner - up Canada Third place Finland Fourth place Olympic Athletes from Russia Tournament statistics Matches played 22 Goals scored 109
(4.95 per match) Attendance 85,565 (3,889 per match) Scoring leader (s) Alina Müller (10 points) MVP Mélodie Daoust ← 2014 2022 →
</item 39>

<item 40>
List of FIFA World Cup finals
The FIFA World Cup is an international association football competition established in 1930. It is contested by the men's national teams of the members of
Fédération Internationale de Football Association (FIFA), the sport's global governing body. The tournament has taken place every four years, except in 1942 and
1946, when the competition was cancelled due to World War II. The most recent World Cup, hosted by Brazil in 2014, was won by Germany, who beat Argentina 1 -- 0
after extra time.
</item 40>

<item 41>
2018 Wimbledon Championships
2018 Wimbledon Championships Date 2 -- 15 July Edition 132nd Grand Slam (ITF) Draw 128S / 64D / 48XD Prize money £34,000,000 Surface Grass Location Church Road
SW19, Wimbledon, London,
</item 41>

<item 42>
Table tennis at the 2012 Summer Olympics – Men's singles
The men's singles table tennis event was part of the table tennis programme at the 2012 Summer Olympics in London. The event took place from Saturday 28 July to
Thursday 2 August 2012 at ExCeL London. The tournament was a single elimination tournament with a third place playoff played between the two losing
semi-finalists. In the 2008 event all three medals were won by Chinese athletes with Ma Lin taking gold.
</item 42>

<item 43>
Oklahoma City
Oklahoma City is the annual host of the Big 12 Baseball Tournament, the World Cup of Softball, and the annual NCAA Women's College World Series. The city has
held the 2005 NCAA Men's Basketball First and Second round and hosted the Big 12 Men's and Women's Basketball Tournaments in 2007 and 2009. The major
universities in the area – University of Oklahoma, Oklahoma City University, and Oklahoma State University – often schedule major basketball games and other
sporting events at Chesapeake Energy Arena and Chickasaw Bricktown Ballpark, although most home games are played at their campus stadiums.
</item 43>

<item 44>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him/her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top-ranked amateur players; professional players were prohibited from participating. This changed with the advent of the open era in
1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia Wade
in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 44>

<item 45>
Challenge Cup
Challenge Cup Current season or competition:: 2017 Challenge Cup Sport Rugby league Instituted 1896 Inaugural season 1896 -- 97 Number of teams 100 + Countries
England Wales Scotland France Canada Winners Hull (5th title) (2017) Most titles Wigan (19 titles) Website challenge cup Broadcast partner Sky Sports BBC
Related competition Super League Championship League 1 National Conference League
</item 45>

<item 46>
Utrecht
The fortified city temporarily fell to the French invasion in 1672 (the Disaster Year); where the French invasion was only stopped west of Utrecht at the Old
Hollandic Waterline. In 1674, only two years after the French left, the centre of Utrecht was struck by a tornado. The halt to building before construction of
flying buttresses in the 15th century now proved to be the undoing of the central section of the cathedral of St Martin church which collapsed; creating the
current Dom square between the tower and choir. In 1713, Utrecht hosted one of the first international peace negotiations when the Treaty of Utrecht settled the
War of the Spanish Succession. Since 1723 Utrecht became the centre of the non-Roman Old Catholic Churches in the world.
</item 46>

<item 47>
FIFA World Rankings
The FIFA World Ranking is a ranking system for men's national teams in association football, currently led by Germany. The teams of the member nations of FIFA,
football's world governing body, are ranked based on their game results with the most successful teams being ranked highest. The rankings were introduced in
December 1992, and eight teams (Argentina, Belgium, Brazil, France, Germany, Italy, the Netherlands and Spain) have held the top position, of which Brazil have
spent longest ranked first.
</item 47>

<item 48>
History of Indian football
Football was introduced to India by British soldiers in the mid-nineteenth century. It spread because of the efforts of Nagendra Prasad Sarbadhikari. In 1888
the Durand Cup was founded by then India's Foreign Secretary, Mortimer Durand at Simla, India. The Durand Cup is the third oldest football competition behind
the FA Cup and the Scottish Cup. It was initiated, as a recreation for British troops stationed in India. Royal Scots Fusiliers won the first edition of the cup
by beating Highland Light Infantry 2 -- 1 in the Final. In 1893 the IFA Shield was founded as the fourth oldest trophy in the world. Calcutta, then capital of
British India, soon became the hub of Indian football. Sarada FC was the oldest Indian football club.
</item 48>

<item 49>
East Germany–West Germany football rivalry
On national team level West Germany played its first post-war international on 22 November 1950 against Switzerland in Stuttgart, while East Germany played
their first game against Poland on 21 September 1952 in Warsaw and its 293rd and last on 12 September 1990 against Belgium in Brussels. The two sides met just
once on senior national team level, on 22 June 1974, in a group game of the 1974 FIFA World Cup, held in West Germany. The game in Hamburg, in front of 62,000,
was won 1 -- 0 by the guest team courtesy to a goal by Jürgen Sparwasser. East Germany finished the tournament in sixth place while West Germany won the FIFA
World Cup. For the East it was the only participation while the West won the 1954 and 1990 editions as well. The two countries never met again at this level
despite West Germany frequently requesting a rematch but the East declining, despite strong interest from East German players, coaches and fans.
</item 49>

<item 50>
UEFA Euro 2016 Final
The UEFA Euro 2016 Final was a football match that took place on 10 July 2016 at the Stade de France in Saint - Denis, France, to determine the winners of UEFA
Euro 2016. Portugal defeated the hosts and two - time winners France 1 -- 0 after extra time, with a goal from substitute Eder, to claim its first major
tournament title. In doing so, they became the tenth nation to win the UEFA European Championship, 12 years after losing their first final at home in 2004.
France became the second host team to lose the final, after Portugal in 2004, and suffered their first defeat at a major tournament hosted in the country since
the 1960 European Nations' Cup third - place playoff against Czechoslovakia. This was the fifth European Championship final to end in a draw after 90 minutes of
play, and the second whose winners were decided by extra time, after the inaugural final in 1960.
</item 50>

<item 51>
2026 FIFA World Cup
''Therefore, the 2026 World Cup could be hosted by one of the remaining four confederations: CONCACAF (North America; last hosted in 1994), CAF (Africa; last
hosted in 2010), CONMEBOL (South America; last hosted in 2014), or OFC (Oceania, never hosted before), or potentially by UEFA in case no bid from those four met
the requirements.
</item 51>

<item 52>
2018 Women's Softball World Championship
2018 Women's Softball World Championship Tournament details Host country Japan Dates 2 -- 12 August 2018 Teams 16 (from 5 continents) Defending champions United
States (2016) Final positions Champions United States (11th title) Runner - up Japan Third place Canada Fourth place Australia Tournament statistics Games
played 73
</item 52>

<item 53>
Aegean dispute
Several of the Aegean issues deal with the delimitation of both countries' zones of influence in the air and on the sea around their respective territories.
These issues owe their virulence to a geographical peculiarity of the Aegean sea and its territories. While the mainland coasts of Greece and Turkey bordering
the Aegean Sea on both sides represent roughly equal shares of its total coastline, the overwhelming number of the many Aegean islands belong to Greece. In
particular, there is a chain of Greek islands lined up along the Turkish west coast (Lesbos, Chios, Samos, and the Dodecanese islands), partly in very close
proximity to the mainland. Their existence blocks Turkey from extending any of its zones of influence beyond a few nautical miles off its coastline. As the
breadth of maritime and areal zones of influence, such as the territorial waters and national airspace, are measured from the nearest territory of the state in
question, including its islands, any possible extension of such zones would necessarily benefit Greece much more than Turkey proportionally.
</item 53>

<item 54>
Brazil at the 2006 FIFA World Cup
The Brazilian team played until the quarter - finals, where they were defeated by France, finishing the tournament in the fifth place -- for the third time in
history (1954 and 1986 were the previous instances).
</item 54>

<item 55>
1994 FIFA World Cup
Brazil won the tournament after beating Italy 3 -- 2 in a penalty shootout at the Rose Bowl in Pasadena, California near Los Angeles, after the game had ended 0
-- 0 after extra time. It was the first World Cup final to be decided on penalties. The victory made Brazil the first nation to win four World Cup titles.
Greece, Nigeria and Saudi Arabia made their first appearances at the tournament, as did Russia, following the breakup of the Soviet Union. A united Germany team
took part in the tournament, as the country was reunified in 1990, a few months after West Germany's victory in the 1990 World Cup.
</item 55>

<item 56>
United States men's national soccer team
The United States men's national soccer team is controlled by the United States Soccer Federation and competes in the Confederation of North, Central American
and Caribbean Association Football. The team has appeared in ten FIFA World Cups, including the first in 1930, where they reached the semi-finals. The U.S.
participated in the 1934 and 1950 World Cups, winning 1 -- 0 against England in the latter. After 1950, the U.S. did not qualify for the World Cup until 1990.
The U.S. hosted the 1994 World Cup, where they lost to Brazil in the round of sixteen. They qualified for five more consecutive World Cups after 1990 (for a
total of seven straight appearances, a feat shared with only seven other nations), becoming one of the tournament's regular competitors and often advancing to
the knockout stage. The U.S. reached the quarter - finals of the 2002 World Cup, where they lost to Germany.
</item 56>

<item 57>
FIFA World Cup
The current format of the competition involves a qualification phase, which currently takes place over the preceding three years, to determine which teams
qualify for the tournament phase, which is often called the World Cup Finals. After this, 32 teams, including the automatically qualifying host nation (s),
compete in the tournament phase for the title at venues within the host nation (s) over a period of about a month.
</item 57>

<item 58>
El Clásico
The rivalry reflected in El Clásico matches comes about as Real Madrid and Barcelona are the most successful football clubs in Spain. As seen below, Barcelona
leads Real Madrid 94 -- 91 in terms of official overall trophies. While the Inter-Cities Fairs Cup is recognised as the predecessor to the UEFA Cup, it was not
organised by UEFA. Consequently, UEFA does not consider clubs' records in the Fairs Cup to be part of their European record. However, FIFA does view the
competition as a major honour.
</item 58>

<item 59>
Modern history
A series of international crises strained the League to its limits, the earliest being the invasion of Manchuria by Japan and the Abyssinian crisis of 1935/36
in which Italy invaded Abyssinia, one of the only free African nations at that time. The League tried to enforce economic sanctions upon Italy, but to no avail.
The incident highlighted French and British weakness, exemplified by their reluctance to alienate Italy and lose her as their ally. The limited actions taken by
the Western powers pushed Mussolini's Italy towards alliance with Hitler's Germany anyway. The Abyssinian war showed Hitler how weak the League was and
encouraged the remilitarization of the Rhineland in flagrant disregard of the Treaty of Versailles. This was the first in a series of provocative acts
culminating in the invasion of Poland in September 1939 and the beginning of the Second World War.
</item 59>

<item 60>
Manchester United F.C. in European football
After their Champions League wins in 1999 and 2008, Manchester United also competed as UEFA's representatives at the 2000 FIFA Club World Championship and the
2008 FIFA Club World Cup. They were knocked out of the 2000 tournament at the group stage, but went on to win the 2008 competition, becoming the first English
side to do so.
</item 60>

<item 61>
1990 Recopa Sudamericana
The 1990 Recopa Sudamericana was the second Recopa Sudamericana, an annual football match between the winners of the previous season's Copa Libertadores and
Supercopa Sudamericana competitions. Originally, the title was to supposed to be disputed on a two-legged series. Due to security concerns on the eventual,
first leg in Colombia and schedule congestion a neutral stadium was chosen for the match to take place. The Orange Bowl in Miami became the venue for this
year's Recopa Sudamericana final.
</item 61>

<item 62>
Gamkapoort Dam
Gamkapoort Dam is a gravity type dam located on the Gamka River, near Prince Albert, Western Cape, South Africa. It was established in 1969 and its primary
purpose is for flood control.
</item 62>

<item 63>
2015 Copa América
Originally, it was to be hosted by Brazil, as suggested by the Brazilian Football Confederation (CBF) in February 2011 due to CONMEBOL's rotation policy of
tournaments being held in alphabetical order. However, due to the organization of the 2013 FIFA Confederations Cup, 2014 FIFA World Cup and the 2016 Summer
Olympics in that country, Brazil decided against also hosting the Copa América. CONMEBOL’s president Nicolas Leoz had mentioned the possibility of the
tournament being organized in Mexico (despite this country not being a member of CONMEBOL) as part of the federation's centenary celebrations. Brazil and
Chile's Football Federations discussed the idea of swapping around the order of being hosts of the 2015 and 2019 tournaments. The swap was made official in May
2012.
</item 63>

<item 64>
2018 Wimbledon Championships
000,000 Surface Grass Location Church Road SW19, Wimbledon, London, United Kingdom Venue All England Lawn Tennis and Croquet Club Champions Men's Singles Novak
Djokovic Women's Singles Angelique Kerber Men's Doubles Mike Bryan / Jack Sock Women's Doubles Barbora Krejčíková / Kateřina Siniaková Mixed Doubles Alexander
Peya / Nicole Melichar Boys' Singles Tseng Chun - hsin Girls' Singles Iga Świątek Boys' Doubles Yankı Erel / Otto Virtanen Girls' Doubles Wang Xinyu / Wang Xiyu
Gentlemen's Invitation Doubles Tommy Haas / Mark Philippoussis Ladies' Invitation Doubles Kim Clijsters / Rennae Stubbs Senior Gentlemen's Invitation Doubles
Jonas Björkman / Todd Woodbridge Wheelchair Men's Singles Stefan Olsson Wheelchair Women's Singles Diede de Groot Wheelchair Men's Doubles Alfie Hewett / Gordon
Reid Wheelchair Women's Doubles Diede de Groot / Yui Kamiji Wheelchair Quad Doubles Andrew Lapthorne / David Wagner ← 2017 Wimbledon Championships 2019 →
</item 64>

<item 65>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 65>

<item 66>
Cricket World Cup
The first World Cup was organised in England in June 1975, with the first ODI cricket match having been played only four years earlier. However, a separate
Women's Cricket World Cup had been held two years before the first men's tournament, and a tournament involving multiple international teams had been held as
early as 1912, when a triangular tournament of Test matches was played between Australia, England and South Africa. The first three World Cups were held in
England. From the 1987 tournament onwards, hosting has been shared between countries under an unofficial rotation system, with fourteen ICC members having
hosted at least one match in the tournament.
</item 66>

<item 67>
FIFA Women's World Cup
The FIFA Women's World Cup is an international football competition contested by the senior women's national teams of the members of Fédération Internationale
de Football Association (FIFA), the sport's global governing body. The competition has been held every four years since 1991, when the inaugural tournament,
then called the FIFA Women's World Championship, was held in China.
</item 67>

<item 68>
Olympic Games ceremony
Each country's delegation is led by a sign with the name of their country and by their nation's flag. Traditionally, Greece always enters first and leads the
parade because of its historical status as the progenitor of the Olympics, and the host nation enters last. All other participating teams enter after Greece and
before the host nation, in order according to a language selected by the organizing committee for those games, which is usually the dominant language in the
area of the host city. Announcers announce each country's name in English, French and the dominant language of the area of the host city, if neither English nor
French is the dominant language.
</item 68>

<item 69>
2014 Kosovo v Haiti football match
Kosovo vs Haiti was the first international match involving the Kosovar national football team to be recognised by FIFA, and the first to take place within
Kosovo. The match was an international friendly between representative teams from Kosovo and Haiti.
</item 69>

<item 70>
Cricket World Cup
Sri Lanka as a co-host of the 1996 Cricket World Cup was the first host to win the tournament though the final was held in Pakistan. India won in 2011 as host
and was the first team to win in a final played in their own country. Australia repeated the feat in 2015. England is the only other host to have made the
final, in 1979. Other countries which have achieved or equalled their best World Cup results while co-hosting the tournament are New Zealand as finalists in
2015; Zimbabwe who reached the Super Six in 2003; and Kenya as semi-finalists in 2003. In 1987, co-hosts India and Pakistan both reached the semi-finals, but
were eliminated by Australia and England respectively. Australia in 1992, England in 1999, South Africa in 2003, and Bangladesh in 2011 have been the host teams
that were eliminated in the first round.
</item 70>

<item 71>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 71>

<item 72>
2009 FIFA Beach Soccer World Cup
The 2009 FIFA Beach Soccer World Cup was the fifth edition of the FIFA Beach Soccer World Cup, governed by FIFA. Previous editions before 2005 were not governed
by FIFA and were held under the title "Beach Soccer World Championships". Overall, this was the fifteenth edition of the World Cup since its establishment in
1995. It took place in Dubai, the United Arab Emirates, the second tournament to take place outside Brazil and the last tournament to take place on an annual
basis, between 16 November and 22 November 2009. The winners of the tournament were Brazil, who won their fourth consecutive FIFA Beach Soccer World Cup title
and their thirteenth title overall.
</item 72>

<item 73>
Santiago Dam
Santiago Dam (also known as Santiago Creek Dam) is an earth/rockfill dam across Santiago Creek in Orange County, in the U.S. state of California, forming Irvine
Lake. The earth dam and its reservoir serve for flood control and recreational purposes. It lies upstream (southeast) from the city of Orange and north of
Irvine. Irvine Lake is the largest body of fresh water entirely in Orange County.
</item 73>

<item 74>
British Masters
The event returned in 2015, being played at Woburn and hosted by golfer Ian Poulter. The 2016 edition was played at The Grove and hosted by Luke Donald. The
2017 tournament was played at Close House Golf Club and hosted by Lee Westwood. The 2018 tournament was played at Walton Heath Golf Club and hosted by Justin
Rose.
</item 74>

<item 75>
Hero World Challenge
Hero World Challenge Tournament information Location The Bahamas Established 2000 Course (s) Albany, New Providence (2015 -- 17) Isleworth Golf & Country Club
(2014) Sherwood Country Club (Dec 2000 -- 13) Greyhawk Golf Club (Jan 2000) Par 72 Length 7,302 yards (6,677 m) Tour (s) PGA Tour (unofficial event) Format
Stroke play Prize fund $3,500,000 Month played December Tournament record score Aggregate 262 Jordan Spieth (2014) To par − 26 Jordan Spieth (2014) Current
champion Rickie Fowler
</item 75>

<item 76>
List of FIFA World Cup records and statistics
1930: Argentina, 18 goals 1934: Italy, 12 goals 1938: Hungary, 15 goals 1950: Brazil, 22 goals 1954: Hungary, 27 goals 1958: France, 23 goals 1962: Brazil, 14
goals 1966: Portugal, 17 goals 1970: Brazil, 19 goals 1974: Poland, 16 goals 1978: Argentina & Netherlands, 15 goals each 1982: France, 16 goals 1986:
Argentina, 14 goals 1990: West Germany, 15 goals 1994: Sweden, 15 goals 1998: France, 15 goals 2002: Brazil, 18 goals 2006: Germany, 14 goals 2010: Germany, 16
goals 2014: Germany, 18 goals 2018: Belgium, 16 goals
</item 76>

<item 77>
Extreme Rules (2018)
The card consisted of twelve matches, including two on the pre-show. In the main event, Dolph Ziggler retained the Intercontinental Championship by defeating
Seth Rollins 5 -- 4 in an Iron Man match that went into sudden death overtime. This was the first time that an Intercontinental Championship match was the main
event of a WWE pay - per - view since Backlash in 2001. In the penultimate match, AJ Styles retained the WWE Championship against Rusev. On the undercard, Alexa
Bliss retained the Raw Women's Championship against Nia Jax in an Extreme Rules match, Bobby Lashley defeated Roman Reigns, and Shinsuke Nakamura defeated Jeff
Hardy for the United States Championship.
</item 77>

<item 78>
Australian Open
The Australian Open is a tennis tournament held annually over the last fortnight of January in Melbourne, Australia. First held in 1905, the tournament is
chronologically the first of the four Grand Slam tennis events of the year -- the other three being the French Open, Wimbledon and the US Open. It features
men's and women's singles; men's, women's and mixed doubles and junior's championships; as well as wheelchair, legends and exhibition events. Prior to 1988 the
tournament had been played on grass courts, but since then two types of hardcourt surfaces have been used at Melbourne Park -- green coloured Rebound Ace up to
2007 and, afterwards, blue Plexicushion.
</item 78>

<item 79>
Rugby League Tri-Nations
The Rugby League Tri-Nations (known as the Gillette Tri-Nations for sponsorship reasons) was a rugby league tournament involving the top three teams in the
sport: Australia, Great Britain and New Zealand and is the predecessor of today's Rugby League Four Nations.
</item 79>

<item 80>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 80>

<item 81>
2016 FIFA Club World Cup
The 2016 FIFA Club World Cup (officially known as the FIFA Club World Cup Japan 2016 presented by Alibaba YunOS Auto for sponsorship reasons) was the 13th
edition of the FIFA Club World Cup, a FIFA - organised international club football tournament between the champion clubs from each of the six continental
confederations, as well as the national league champion from the host country. The tournament was hosted by Japan. Real Madrid won their second Club World Cup,
defeating hosts Kashima Antlers in the final.
</item 81>

<item 82>
World Open (snooker)
Following Barry Hearn's takeover of the World Professional Billiards and Snooker Association, the Grand Prix was reformatted and renamed to World Open. The
event gave a chance for amateurs to play alongside professionals. The amateurs had to win 3 matches to qualify for the main draw. On 9 January 2012 it was
announced, that the World Open would be held in the next five years in Haikou on the Hainan Island. In November 2014, it was announced that the tournament would
not be held in the 2014 / 2015 season after the contract with the promoter was not renewed and a new venue was not found in time. The event returned in the 2016
/ 2017 season.
</item 82>

<item 83>
2018 FIFA World Cup
2018 FIFA World Cup Чемпионат мира по футболу FIFA 2018 Chempionat mira po futbolu FIFA 2018 2018 FIFA World Cup official logo Tournament details Host country
Russia Dates 14 June -- 15 July Teams 32 (from 5 confederations) Venue (s) 12 (in 11 host cities) Final positions Champions France (2nd title) Runners - up
Croatia Third place Belgium Fourth place England Tournament statistics Matches played 64 Goals scored 169 (2.64 per match) Attendance 3,031,768 (47,371 per
match) Top scorer (s) Harry Kane (6 goals) Best player (s) Luka Modrić Best young player Kylian Mbappé Best goalkeeper Thibaut Courtois Fair play award Spain ←
2014 2022 →
</item 83>

<item 84>
Myanmar
Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN
chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring
Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also
remains an issue between Bangladesh and Myanmar.
</item 84>

<item 85>
2015 Wimbledon Championships
The 2015 Wimbledon Championships was a Grand Slam tennis tournament which took place at the All England Lawn Tennis and Croquet Club in Wimbledon, London,
United Kingdom, from 29 June to 12 July 2015.
</item 85>

<item 86>
Adidas Telstar 18
The Adidas Telstar 18 was the official match ball of the 2018 FIFA World Cup, which was held in the Russian Federation. It is designed by the company Adidas, a
FIFA Partner and FIFA World Cup official match ball supplier since 1970, and based on the concept of the first Adidas's World Cup match ball.
</item 86>

<item 87>
2017 FIFA Confederations Cup
Russia was announced as the hosts on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in
four different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third
time the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six
winners of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 87>

<item 88>
Ice hockey at the 2018 Winter Olympics – Men's tournament
The men's tournament in ice hockey at the 2018 Winter Olympics was held in Gangneung, South Korea between 14 and 25 February 2018. Twelve countries qualified
for the tournament; eight of them did so automatically by virtue of their ranking by the International Ice Hockey Federation, one, South Korea, automatically
qualified as hosts, while the three others took part in a qualification tournament.
</item 88>

<item 89>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 89>

<item 90>
That Dam
That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to
protect them from an invasion by the Siamese army in 1827.
</item 90>

<item 91>
French Open
The French Open (French: Championnats Internationaux de France de Tennis), also called Roland - Garros (French: (ʁɔlɑ̃ ɡaʁos)), is a major tennis tournament
held over two weeks between late May and early June at the Stade Roland - Garros in Paris, France. The venue is named after the French aviator Roland Garros. It
is the premier clay court tennis championship event in the world and the second of four annual Grand Slam tournaments, the other three being the Australian
Open, Wimbledon and the US Open. The French Open is currently the only Grand Slam event held on clay, and it is the zenith of the spring clay court season.
Because of the seven rounds needed for a championship, the slow - playing surface and the best - of - five - set men's singles matches (without a tiebreak in
the final set), the event is widely considered to be the most physically demanding tennis tournament in the world.
</item 91>

<item 92>
FIFA World Cup
FIFA World Cup Founded 1930; 88 years ago (1930) Region International (FIFA) Number of teams 32 (finals) 211 (eligible to enter qualification) Related
competitions FIFA Confederations Cup Current champions France (2nd title) Most successful team (s) Brazil (5 titles) Television broadcasters List of
broadcasters Website fifa.com/worldcup/
</item 92>

<item 93>
Switzerland
Swiss are fans of football and the national team is nicknamed the 'Nati'. The headquarters of the sport's governing body, the International Federation of
Association Football (FIFA), is located in Zürich. Switzerland hosted the 1954 FIFA World Cup, and was the joint host, with Austria, of the Euro 2008
tournament. The Swiss Super League is the nation's professional club league. For the Brasil 2014 World Cup finals tournament, the country's German-speaking
cantons will be closely monitored by local police forces to prevent celebrations beyond one hour after matches end. Europe's highest football pitch, at 2,000
metres (6,600 ft) above sea level, is located in Switzerland and is named the Ottmar Hitzfeld Stadium.
</item 93>

<item 94>
Montreal Impact
The Montreal Impact () is a Canadian professional soccer team based in Montreal, Quebec. The Impact competes as a member of the Eastern Conference in Major
League Soccer (MLS). The team began play in 2012 as an expansion team of the league, being the league's third Canadian club, and replaced the North American
Soccer League team of the same name.
</item 94>

<item 95>
2016 UEFA Champions League Final
The 2016 UEFA Champions League Final was the final match of the 2015 -- 16 UEFA Champions League, the 61st season of Europe's premier club football tournament
organised by UEFA, and the 24th season since it was renamed from the European Champion Clubs' Cup to the UEFA Champions League. It was played at the San Siro
stadium in Milan, Italy, on 28 May 2016, between Spanish teams Real Madrid and Atlético Madrid, in a repeat of the 2014 final. It was the second time in the
tournament's history that both finalists were from the same city. Real Madrid won 5 -- 3 on a penalty shoot - out after a 1 -- 1 draw at the end of extra time,
securing a record - extending 11th title in the competition.
</item 95>

<item 96>
1995 Open 13
The 1995 Open 13 was a men's Association of Tennis Professionals tennis tournament held in Marseille, France and played on indoor carpet courts. The event was
part of the World Series of the 1995 ATP Tour. It was the third edition of the tournament and was held from 6 February to 13 February 1995. Boris Becker won the
singles title.
</item 96>

<item 97>
Premier League
Between the 1992–93 season and the 2012–13 season, Premier League clubs had won the UEFA Champions League four times (as well as supplying five of the
runners-up), behind Spain's La Liga with six wins, and Italy's Serie A with five wins, and ahead of, among others, Germany's Bundesliga with three wins (see
table here). The FIFA Club World Cup (or the FIFA Club World Championship, as it was originally called) has been won by Premier league clubs once (Manchester
United in 2008), and they have also been runners-up twice, behind Brazil's Brasileirão with four wins, and Spain's La Liga and Italy's Serie A with two wins
each (see table here).
</item 97>

<item 98>
Yaté Dam
The Yaté Dam is an arch dam on the Yaté River in Yaté commune of New Caledonia, France. The primary purpose of the dam is hydroelectric power generation and it
supports a 68 MW power station. Plans for the project began in the early 1950s and the dam was designed by Coyne et Bellier. The owner and operator of the
project, New Caledonian Society Energy (ENERCAL), was established on 27 August 1955 to implement the project. Construction began that year and the power station
was commissioned in 1958. The dam and entire scheme was inaugurated by Jacques Soustelle, then Minister of State in charge of Overseas Departments, on 21
September 1959. It is the tallest dam and creates the largest reservoir in New Caledonia.
</item 98>

<item 99>
1993 US Open – Men's Doubles
The Men's Doubles tournament at the 1993 US Open was held from August 30 to September 12, 1993, on the outdoor hard courts at the USTA National Tennis Center in
New York City, United States. Ken Flach and Rick Leach won the title, defeating Karel Nováček and Martin Damm in the final.
</item 99>

<item 100>
Chaffey Dam
Chaffey Dam is a minor ungated rock fill with clay core embankment dam with an uncontrolled "morning glory" spillway across the Peel River, located upstream of
the city of Tamworth, in the New England region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply, and water
conservation.
</item 100>
=== END ITEM id=2e4b7b1ded9b34af ===
