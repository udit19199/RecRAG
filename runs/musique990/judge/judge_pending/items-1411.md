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

=== ITEM id=1d13964109c7749a ===
Gold sentences and facts:
Sentence 0: Swiss are fans of football and the national team is nicknamed the 'Nati'. The headquarters of the sport's governing body, the International Federation of Association Football (FIFA), is located in Zürich. Switzerland hosted the 1954 FIFA World Cup, and was the joint host, with Austria, of the Euro 2008 tournament. The Swiss Super League is the nation's professional club league. For the Brasil 2014 World Cup finals tournament, the country's German-speaking cantons will be closely monitored by local police forces to prevent celebrations beyond one hour after matches end. Europe's highest football pitch, at 2,000 metres (6,600 ft) above sea level, is located in Switzerland and is named the Ottmar Hitzfeld Stadium.
  Fact 0.0: Swiss are fans of football.
  Fact 0.1: The Swiss national team is nicknamed the 'Nati'.
  Fact 0.2: The headquarters of FIFA, the International Federation of Association Football, is located in Zürich.
  Fact 0.3: FIFA is the sport's governing body.
  Fact 0.4: Switzerland hosted the 1954 FIFA World Cup.
  Fact 0.5: Switzerland was the joint host, with Austria, of the Euro 2008 tournament.
  Fact 0.6: The Swiss Super League is the nation's professional club league.
  Fact 0.7: For the Brasil 2014 World Cup finals tournament, the country's German-speaking cantons will be closely monitored by local police forces.
  Fact 0.8: The monitoring is to prevent celebrations beyond one hour after matches end.
  Fact 0.9: Europe's highest football pitch is located in Switzerland.
  Fact 0.10: Europe's highest football pitch is at 2,000 metres (6,600 ft) above sea level.
  Fact 0.11: Europe's highest football pitch is named the Ottmar Hitzfeld Stadium.
Sentence 1: Kosovo vs Haiti was the first international match involving the Kosovar national football team to be recognised by FIFA, and the first to take place within Kosovo. The match was an international friendly between representative teams from Kosovo and Haiti.
  Fact 1.0: Kosovo vs Haiti was the first international match involving the Kosovar national football team to be recognised by FIFA.
  Fact 1.1: Kosovo vs Haiti was the first international match involving the Kosovar national football team to take place within Kosovo.
  Fact 1.2: Kosovo vs Haiti was an international friendly.
  Fact 1.3: Kosovo vs Haiti was between representative teams from Kosovo and Haiti.

Retrieved items:
<item 1>
Basotho National Party
The Basotho National Party is a political party in Lesotho, founded in the 1959 as the Basutoland National Party by Leabua Jonathan. He was Prime Minister from
1965 until the coup of 1986.
</item 1>

<item 2>
Gambia women's national football team
The Gambia Women's National Football Team represents the Gambia in international football competition. The team, however, has not competed in a match recognised
by FIFA, the sport's international governing body, despite that organised women's football has been played in the country since 1998. The Gambia has two youth
teams, an under-17 side that has competed in FIFA U-17 Women's World Cup qualifiers, and an under-19 side that withdrew from regional qualifiers for an under-19
World Cup. The development of a national team faces challenges similar to those across Africa, although the national football association has four staff members
focusing on women's football.
</item 2>

<item 3>
Fatorda Stadium
In 2006, before the 2007–08 I-League, all four Goan clubs (Dempo S.C., Churchill Brothers S.C., Salgaocar S.C., and Sporting Clube de Goa) announced that The
Fatorda would be used as the home for all four teams' I-League matches. In 2014 Indian Super League club FC Goa announced it as their home ground.
</item 3>

<item 4>
Olympic Games ceremony
Each country's delegation is led by a sign with the name of their country and by their nation's flag. Traditionally, Greece always enters first and leads the
parade because of its historical status as the progenitor of the Olympics, and the host nation enters last. All other participating teams enter after Greece and
before the host nation, in order according to a language selected by the organizing committee for those games, which is usually the dominant language in the
area of the host city. Announcers announce each country's name in English, French and the dominant language of the area of the host city, if neither English nor
French is the dominant language.
</item 4>

<item 5>
Samoa
Rugby union is the national sport in Samoa and the national team, nicknamed the Manu Samoa, is consistently competitive against teams from vastly more populous
nations. Samoa has competed at every Rugby World Cup since 1991, and made the quarter finals in 1991, 1995 and the second round of the 1999 world cup. At the
2003 world cup, Manu Samoa came close to beating eventual world champions, England. Samoa also played in the Pacific Nations Cup and the Pacific Tri-Nations The
sport is governed by the Samoa Rugby Football Union, who are members of the Pacific Islands Rugby Alliance, and thus, also contribute to the international
Pacific Islanders rugby union team.
</item 5>

<item 6>
Samoa
Rugby union is the national sport in Samoa and the national team, nicknamed the Manu Samoa, is consistently competitive against teams from vastly more populous
nations. Samoa has competed at every Rugby World Cup since 1991, and made the quarter finals in 1991, 1995 and the second round of the 1999 World Cup. At the
2003 world cup, Manu Samoa came close to beating eventual world champions, England. Samoa also played in the Pacific Nations Cup and the Pacific Tri-Nations.
The sport is governed by the Samoa Rugby Football Union, who are members of the Pacific Islands Rugby Alliance, and thus, also contribute to the international
Pacific Islanders rugby union team.
</item 6>

<item 7>
List of FIFA World Cup finals
The FIFA World Cup is an international association football competition established in 1930. It is contested by the men's national teams of the members of
Fédération Internationale de Football Association (FIFA), the sport's global governing body. The tournament has taken place every four years, except in 1942 and
1946, when the competition was cancelled due to World War II. The most recent World Cup, hosted by Brazil in 2014, was won by Germany, who beat Argentina 1 -- 0
after extra time.
</item 7>

<item 8>
Greece
The Greek national football team, ranking 12th in the world in 2014 (and having reached a high of 8th in the world in 2008 and 2011), were crowned European
Champions in Euro 2004 in one of the biggest upsets in the history of the sport and became one of the most successful national teams in European football, being
one of only nine national teams to have won the UEFA European Championship. The Greek Super League is the highest professional football league in the country
comprising eighteen teams. The most successful are Olympiacos, Panathinaikos, AEK Athens and PAOK.
</item 8>

<item 9>
New Haven, Connecticut
New Haven has a history of professional sports franchises dating back to the 19th century and has been the home to professional baseball, basketball, football,
hockey, and soccer teams—including the New York Giants of the National Football League from 1973 to 1974, who played at the Yale Bowl. Throughout the second
half of the 20th century, New Haven consistently had minor league hockey and baseball teams, which played at the New Haven Arena (built in 1926, demolished in
1972), New Haven Coliseum (1972–2002), and Yale Field (1928–present).
</item 9>

<item 10>
Premier League
The Football Association Premier League Ltd (FAPL) is operated as a corporation and is owned by the 20 member clubs. Each club is a shareholder, with one vote
each on issues such as rule changes and contracts. The clubs elect a chairman, chief executive, and board of directors to oversee the daily operations of the
league. The Football Association is not directly involved in the day - to - day operations of the Premier League, but has veto power as a special shareholder
during the election of the chairman and chief executive and when new rules are adopted by the league.
</item 10>

<item 11>
2009 FIFA Beach Soccer World Cup
The 2009 FIFA Beach Soccer World Cup was the fifth edition of the FIFA Beach Soccer World Cup, governed by FIFA. Previous editions before 2005 were not governed
by FIFA and were held under the title "Beach Soccer World Championships". Overall, this was the fifteenth edition of the World Cup since its establishment in
1995. It took place in Dubai, the United Arab Emirates, the second tournament to take place outside Brazil and the last tournament to take place on an annual
basis, between 16 November and 22 November 2009. The winners of the tournament were Brazil, who won their fourth consecutive FIFA Beach Soccer World Cup title
and their thirteenth title overall.
</item 11>

<item 12>
Caribbean and Central America Action
Caribbean and Central American Action is a 501(c)3 non-profit organization which has hosted the annual Miami Conference on the Caribbean & Central America for
the past 33 years.
</item 12>

<item 13>
Wales at the FIFA World Cup
The FIFA World Cup is an international association football competition contested by the men's national teams of the members of Fédération Internationale de
Football Association (FIFA), the sport's global governing body. The championship has been contested every four years since the first tournament in 1930, except
in 1942 and 1946, due to World War II. The Wales national football team has entered every World Cup since the 1950 tournament, but to date has only qualified
for one World Cup, in 1958. On that occasion, they reached the quarter - finals before being eliminated by eventual winners Brazil.
</item 13>

<item 14>
Iglesia Maradoniana
The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they
believe to be the best player of all time.
</item 14>

<item 15>
FIFA World Rankings
The FIFA World Ranking is a ranking system for men's national teams in association football, currently led by Germany. The teams of the member nations of FIFA,
football's world governing body, are ranked based on their game results with the most successful teams being ranked highest. The rankings were introduced in
December 1992, and eight teams (Argentina, Belgium, Brazil, France, Germany, Italy, the Netherlands and Spain) have held the top position, of which Brazil have
spent longest ranked first.
</item 15>

<item 16>
Thomas D'Alesandro Stadium
Thomas D'Alesandro Stadium, known as Kiryat Haim Stadium, is a multi-purpose stadium in Kiryat Haim, Israel. It is currently used mostly for football matches
and is the home stadium of Hapoel Haifa's youth teams. It used to be home to the first teams of Hapoel as well as Maccabi Haifa, but was replaced by Kiryat
Eliezer Stadium in 1955.
</item 16>

<item 17>
New Plaza Stadium
New Plaza Stadium (Simplified Chinese: 佛山新广场体育场) was a multi-use stadium in Foshan, China. It was used mostly for football matches and was one of the six
stadiums used for the 1991 FIFA Women's World Cup. The stadium was a capacity of 14,000 people.
</item 17>

<item 18>
New Orleans Saints
The New Orleans Saints are a professional American football team based in New Orleans, Louisiana. The Saints currently compete in the National Football League
(NFL) as a member of the league's National Football Conference (NFC) South division. The team was founded by John W. Mecom Jr., David Dixon and the city of New
Orleans. The Saints began play in Tulane Stadium in 1967.
</item 18>

<item 19>
United States Department of Homeland Security
United States Department of Homeland Security Seal of the U.S. Department of Homeland Security Flag of the U.S. Department of Homeland Security Nebraska Avenue
Complex, DHS headquarters Agency overview Formed November 25, 2002; 15 years ago (2002 - 11 - 25) Jurisdiction United States Headquarters Nebraska Avenue
Complex, Washington, D.C., U.S. 38 ° 56 ′ 17 ''N 77 ° 4 ′ 56'' W ﻿ / ﻿ 38.93806 ° N 77.08222 ° W ﻿ / 38.93806; - 77.08222 Employees 229,000 (2017) Annual budget
$40.6 billion (2017) Agency executives Kirstjen Nielsen, Secretary Elaine Duke, Deputy Secretary Child agencies United States Citizenship and Immigration
Services U.S. Customs and Border Protection Federal Emergency Management Agency U.S.
</item 19>

<item 20>
Tempête FC
Tempête Football Club is a professional football club based in Saint-Marc, Haiti. The club was founded in 1970 and competes in Haiti's top league, Ligue
Haïtienne.
</item 20>

<item 21>
De Herdgang
De Herdgang is a football training facility in Eindhoven, Netherlands. It serves as the training ground and youth academy of PSV Eindhoven and also accommodates
its amateur teams. As of the 2014/2015 season Jong PSV play their home games at this facility.
</item 21>

<item 22>
Bassel al-Assad Stadium (Homs)
Bassel al-Assad Stadium () is a multi-use stadium located in the Baba Amr district in the city of Homs, Syria. It was opened in 2000, and is mostly used for
football matches and serves as a second venue for the football clubs of al-Karamah SC and al-Wathba SC. Located in the Baba Amr district of the city, the
stadium is able to hold up to 25,000 spectators. It was renovated in 2010.
</item 22>

<item 23>
Paul Koulibaly
Keba Paul Koulibaly is a Burkinabé football defender who plays for the Burkina Faso national football team. He plays as a centre back or a left back. He
currently plays for ENPPI Club in Egypt.
</item 23>

<item 24>
National Hockey League
The National Hockey League (NHL; French: Ligue nationale de hockey -- LNH) is a professional ice hockey league in North America, currently comprising 31 teams:
24 in the United States and 7 in Canada. The NHL is considered to be the premier professional ice hockey league in the world, and one of the major professional
sports leagues in the United States and Canada. The Stanley Cup, the oldest professional sports trophy in North America, is awarded annually to the league
playoff champion at the end of each season.
</item 24>

<item 25>
Hapoel Rishon LeZion F.C.
Hapoel Rishon LeZion F.C. () is an Israeli football club which currently plays in Liga Leumit, Israel's second football division. Home matches are hosted at the
Haberfeld Stadium. In 1991, the club changed its name to Hapoel Ironi Rishon LeZion (), and in June 2008 the name was switched back to Hapoel Rishon LeZion
following a change in ownership.
</item 25>

<item 26>
Frans Ananias
Frans Ananias (born 1 December 1972) is a retired Namibian footballer. He competed for the Namibia national football team from 1996–1998, including the 1998
African Cup of Nations.
</item 26>

<item 27>
Saint Helena
Executive authority in Saint Helena is vested in Queen Elizabeth II and is exercised on her behalf by the Governor of Saint Helena. The Governor is appointed by
the Queen on the advice of the British government. Defence and Foreign Affairs remain the responsibility of the United Kingdom.
</item 27>

<item 28>
Saint Helena
Sports played on the island include football, cricket, volleyball, tennis, golf, motocross, shooting sports and yachting. Saint Helena has sent teams to a
number of Commonwealth Games. Saint Helena is a member of the International Island Games Association. The Saint Helena cricket team made its debut in
international cricket in Division Three of the African region of the World Cricket League in 2011.
</item 28>

<item 29>
NATO
The North Atlantic Treaty Organization (NATO / ˈneɪtoʊ /; French: Organisation du Traité de l'Atlantique Nord; OTAN), also called the North Atlantic Alliance,
is an intergovernmental military alliance between 29 North American and European countries. The organization implements the North Atlantic Treaty that was
signed on 4 April 1949. NATO constitutes a system of collective defence whereby its independent member states agree to mutual defence in response to an attack
by any external party. NATO's Headquarters are located in Haren, Brussels, Belgium, while the headquarters of Allied Command Operations is near Mons, Belgium.
</item 29>

<item 30>
United Nations Security Council Resolution 862
United Nations Security Council resolution 862, adopted unanimously on 31 August 1993, after recalling resolutions 841 (1993), 861 (1993) and an agreement
between the President of Haiti and the Commander-in-Chief of the Armed Forces of Haiti, the Council reaffirmed the international community's commitment to a
solution in Haiti and discussed the establishment of a new police force in Haiti under a proposed United Nations Mission in Haiti (UNMIH).
</item 30>

<item 31>
National Football League team captains
Players who have been named a team captain typically have a ``C ''patch on their jerseys. There is a standard design used by all teams participating in the
captaincy program. The patches are in team colors and are worn on the front left or right breast (depending on other patches, etc. worn by the specific team).
The number of stars filled in on the patch represents the number of consecutive years that player has been named captain by that team. If they've been named
captain for longer than four years, the`` C'' on the patch is gold. Some teams (e.g. Pittsburgh and New England) do not have this patch on their jerseys but
still designate captains. In the case of the Green Bay Packers, they would use weekly captains during the regular season, but would switch to assigning captains
whenever they qualify for the playoffs.
</item 31>

<item 32>
Madawa Macrada
Madawa Macrada is a Chadian football player and the member of Chad national football team. He has 2 caps for national team earned in qualifying matches for 2012
Africa Cup of Nations. He plays club football in Gazelle FC in Chad.
</item 32>

<item 33>
Vatican Cricket Team
The Vatican Cricket Team is an amateur cricket team established by the Vatican to help establish ties between the Catholic Church and countries and regions
where the sport is popular including India and the Caribbean and to encourage inter-faith dialogue.
</item 33>

<item 34>
FIFA World Cup
The current format of the competition involves a qualification phase, which currently takes place over the preceding three years, to determine which teams
qualify for the tournament phase, which is often called the World Cup Finals. After this, 32 teams, including the automatically qualifying host nation (s),
compete in the tournament phase for the title at venues within the host nation (s) over a period of about a month.
</item 34>

<item 35>
2001 World Men's Handball Championship
The 2001 World Men's Handball Championship took place in France from 23 January to 4 February 2001. It was the 17th edition of the World Championship in team
handball and the hosts won the championship.
</item 35>

<item 36>
Arkansas Razorbacks football
The Arkansas Razorbacks football program represents the University of Arkansas, located in Fayetteville, Arkansas, in the sport of American football. The
Razorbacks compete in the Football Bowl Subdivision (FBS) of the National Collegiate Athletic Association (NCAA) and the Western Division of the Southeastern
Conference (SEC). The program has 1 claimed national championship awarded by the Football Writers Association of America (FWAA) and Helms Athletic Foundation
(HAF) in 1964, 1 unclaimed national championship awarded by the Foundation for the Analysis of Competitions and Tournaments (FACT) in 1977, 13 conference
championships, 45 All - Americans, and an all - time record of 701 -- 475 -- 40. The Razorbacks are the 23rd - ranked team in college football history by total
number of wins. Home games are played at locations on or near the two largest campuses of the University of Arkansas System: Donald W. Reynolds Razorback
Stadium in Fayetteville, and War Memorial Stadium in Little Rock.
</item 36>

<item 37>
Port-au-Prince
The city of Port - au - Prince is on the Gulf of Gonâve: the bay on which the city lies, which acts as a natural harbor, has sustained economic activity since
the civilizations of the Arawaks. It was first incorporated under French colonial rule in 1749. The city's layout is similar to that of an amphitheatre;
commercial districts are near the water, while residential neighborhoods are located on the hills above. Its population is difficult to ascertain due to the
rapid growth of slums in the hillsides above the city; however, recent estimates place the metropolitan area's population at around 3.7 million, nearly half of
the country's national population. The city was catastrophically affected by a devastating earthquake in 2010, with large numbers of structures damaged or
destroyed. Haiti's government estimated the death toll to be 230,000.
</item 37>

<item 38>
1998 FIFA World Cup
The tournament was won by host country France, who beat defending champions Brazil 3 -- 0 in the final. France won their first title, becoming the seventh
nation to win a World Cup, and the sixth (after Uruguay, Italy, England, West Germany and Argentina) to win the tournament on home soil. Croatia, Jamaica, Japan
and South Africa made their first appearances in the finals.
</item 38>

<item 39>
Palau Tiger Team
Palau Tiger Team was a Palauan association football club which competed in the Palau Soccer League, the top level league in Palau, in 2006-07, when they
finished fourth losing 2-4 to Mount Everest Nepal in the third place play-off. Due to fragmentary records, it is not known how many other seasons they competed.
</item 39>

<item 40>
Henri Caroine
Henri Caroine (born 7 September 1981) is a Tahitian footballer currently playing for Horizon Patho. He is a member of Tahiti national football team.
</item 40>

<item 41>
Centro Social Deportivo Barber
Sport Voetbal Centro Social Deportivo Barber is a Curaçao football team located in WestPunt municipality Barber, and playing in the Curaçao League First
Division.
</item 41>

<item 42>
Fair Antigua, We Salute Thee
``Fair Antigua, We Salute Thee ''is the national anthem of Antigua and Barbuda. Written by Novelle Hamilton Richards and composed by Walter Garnet Picart
Chambers, it was adopted as the anthem in 1967 while Antigua and Barbuda were still a British colony. It was adopted as the national anthem upon independence in
1981.`` God Save the Queen'' is still the royal anthem.
</item 42>

<item 43>
Halifax International Airport Authority
The Halifax International Airport Authority (HIAA) is a Canadian airport authority charged with operating Halifax Stanfield International Airport on behalf of
Transport Canada.
</item 43>

<item 44>
Brazil at the 2006 FIFA World Cup
The Brazilian team played until the quarter - finals, where they were defeated by France, finishing the tournament in the fifth place -- for the third time in
history (1954 and 1986 were the previous instances).
</item 44>

<item 45>
2014–15 Oman Professional League
The 2014-15 Oman Professional League (known as the "Omantel Professional League" for sponsorship reasons) was the 39th edition of the top football league in
Oman. The season began on 11 September 2014, and concluded on 28 May 2015. Al-Nahda Club were the defending champions, having won their third title in the
previous 2013–14 season. On Saturday, 9 May 2015, Al-Oruba SC were crowned the champions of the 2014–15 Oman Professional League with three games to spare after
Sur SC was held to a 2-2 draw by Al-Suwaiq Club at the Al-Seeb Stadium. Al-Oruba who had beaten Sohar SC, 1-0 on Friday took their tally to 48 points from 23
matches, gaining an unassailable lead of eight points ahead of second-placed Sur. Sur, which needed to win on Saturday to keep their title hopes alive, and
settled for one point to take its tally to 40 points, helping the fierce rivals from Sur city to win their 4th domestic title.
</item 45>

<item 46>
Fleur-de-lis
The fleur - de-lis is used by a number of sports teams, especially when it echoes a local flag. This is true with the former Quebec Nordiques National Hockey
League team and the former Montreal Expos Major League Baseball team, the Serie A team Fiorentina, the Bundesliga side SV Darmstadt 98 (also known as Die Lilien
-- The Lilies), the Major League Soccer team the Montreal Impact, the sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League, the
Rugby League team Wakefield Trinity Wildcats and the NPSL team Detroit City FC. Marc - André Fleury, a Canadian ice hockey goaltender, has a fleur - de-lis logo
on his mask. The UFC Welterweight Champion from 2006 to 2013, Georges St - Pierre, has a tattoo of the fleur - de-lis on his right calf. The IT University of
Copenhagen's soccer team ITU F.C. has it in their logo. France used the symbol in the official emblem on the 2019 FIFA Women's World Cup
</item 46>

<item 47>
2014 Kosovo v Haiti football match
Kosovo vs Haiti was the first international match involving the Kosovar national football team to be recognised by FIFA, and the first to take place within
Kosovo. The match was an international friendly between representative teams from Kosovo and Haiti.
</item 47>

<item 48>
Switzerland
Swiss are fans of football and the national team is nicknamed the 'Nati'. The headquarters of the sport's governing body, the International Federation of
Association Football (FIFA), is located in Zürich. Switzerland hosted the 1954 FIFA World Cup, and was the joint host, with Austria, of the Euro 2008
tournament. The Swiss Super League is the nation's professional club league. For the Brasil 2014 World Cup finals tournament, the country's German-speaking
cantons will be closely monitored by local police forces to prevent celebrations beyond one hour after matches end. Europe's highest football pitch, at 2,000
metres (6,600 ft) above sea level, is located in Switzerland and is named the Ottmar Hitzfeld Stadium.
</item 48>

<item 49>
Assam Football Association
Assam Football Association was formed in 1951, but the game of football has been played since before independence of India. The game of Football was introduced
by and an institution and some individual persons. It is affiliated to the All India Football Federation, Assam council of sports and Assam Olympic association.
The association controls men and women football game in the state of Assam. The game of football is very much popular in the four district viz. Dibrugarh,
Kokrajhar, Karbi Anglong and Dima Hasao. The team of Association member is four years. The Nature of election of office bearers is based on the affiliated
district units of football to Assam Football Association.
</item 49>

<item 50>
2018 FIFA World Cup
The 2018 FIFA World Cup is the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is currently ongoing in Russia starting from 14 June and will end with the final match on 15 July 2018. The country was awarded the
hosting rights on 2 December 2010.
</item 50>

<item 51>
Reda Shehata
Reda Shehata (born January 24, 1981 in Egypt) is an Egyptian football midfielder. He is a member of the Egypt national football team.
</item 51>

<item 52>
2020 AFC U-23 Championship qualification
Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification
despite having automatically qualified for the final tournament.
</item 52>

<item 53>
2013 Houphouët-Boigny stampede
The 2013 Houphouët-Boigny stampede occurred as crowds departed a New Year's Eve fireworks display in the early hours of 1 January 2013 near the Félix
Houphouët-Boigny Stadium in Abidjan, Ivory Coast. It resulted in 61 deaths and over 200 injuries, mostly women and children. This was the second time in four
years that a fatal stampede occurred at the stadium.
</item 53>

<item 54>
UDRA
UDRA (União Desportiva Rei Amador) is a football club that plays in the São Tomé and Príncipe Championship. The team is based in the southern part of the island
of São Tomé in the city of São João dos Angolares and plays at Campo de Ribeira Peixe nearby. The club is named after Rei Amador, a slave king in Angolares
mythology.
</item 54>

<item 55>
2015 Copa América
Originally, it was to be hosted by Brazil, as suggested by the Brazilian Football Confederation (CBF) in February 2011 due to CONMEBOL's rotation policy of
tournaments being held in alphabetical order. However, due to the organization of the 2013 FIFA Confederations Cup, 2014 FIFA World Cup and the 2016 Summer
Olympics in that country, Brazil decided against also hosting the Copa América. CONMEBOL’s president Nicolas Leoz had mentioned the possibility of the
tournament being organized in Mexico (despite this country not being a member of CONMEBOL) as part of the federation's centenary celebrations. Brazil and
Chile's Football Federations discussed the idea of swapping around the order of being hosts of the 2015 and 2019 tournaments. The swap was made official in May
2012.
</item 55>

<item 56>
FIFA Women's World Cup
The FIFA Women's World Cup is an international football competition contested by the senior women's national teams of the members of Fédération Internationale
de Football Association (FIFA), the sport's global governing body. The competition has been held every four years since 1991, when the inaugural tournament,
then called the FIFA Women's World Championship, was held in China.
</item 56>

<item 57>
American football
American football Larry Fitzgerald (in blue) catches a pass while Cortland Finnegan (in red) plays defense at the 2009 Pro Bowl. Highest governing body IFAF
Nicknames Football gridiron First played November 6, 1869 New Brunswick, New Jersey, United States (Princeton vs. Rutgers) Characteristics Contact Full -
contact Team members 11 (both teams may freely substitute players between downs) Type Team sport ball game Equipment Football (leather prolate spheroid)
Football helmet Pads (shoulder and knee) Venue Football field (rectangular: 120 yards long, 53 1 / 3 yards wide) Glossary Glossary of American football Presence
Country or region Worldwide (most prominent in North America, Europe, and Japan) Olympic No (demonstrated at the 1932 Summer Olympics) World Games Yes
(invitational sport at 2005 and 2017 Games).
</item 57>

<item 58>
United States men's national soccer team
The United States men's national soccer team is controlled by the United States Soccer Federation and competes in the Confederation of North, Central American
and Caribbean Association Football. The team has appeared in ten FIFA World Cups, including the first in 1930, where they reached the semi-finals. The U.S.
participated in the 1934 and 1950 World Cups, winning 1 -- 0 against England in the latter. After 1950, the U.S. did not qualify for the World Cup until 1990.
The U.S. hosted the 1994 World Cup, where they lost to Brazil in the round of sixteen. They qualified for five more consecutive World Cups after 1990 (for a
total of seven straight appearances, a feat shared with only seven other nations), becoming one of the tournament's regular competitors and often advancing to
the knockout stage. The U.S. reached the quarter - finals of the 2002 World Cup, where they lost to Germany.
</item 58>

<item 59>
ISO 3166-2:GN
ISO 3166-2:GN is the entry for Guinea in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 59>

<item 60>
FC Barcelona
Barcelona Full name Futbol Club Barcelona Nickname (s) Barça or Blaugrana (team) Culés or Barcelonistas (supporters) Blaugranes or Azulgranas (supporters) Short
name FCB Founded 29 November 1899; 117 years ago (1899 - 11 - 29) as Foot - Ball Club Barcelona Ground Camp Nou Ground Capacity 99,354 President Josep Maria
Bartomeu Coach Ernesto Valverde League La Liga 2016 -- 17 La Liga, 2nd Website Club website Home colours Away colours Third colours Current season
</item 60>

<item 61>
Zavon Hines
Hines was born in Jamaica but has represented England at under-21 level. He began his career with West Ham United as a product of their youth team and has also
played for Burnley, Bradford City and on loan at Coventry City and Bournemouth.
</item 61>

<item 62>
Ariyana Gostar Kish F.C.
They competed in the 2010–11 Iran Football's 2nd Division. In 2011, the license of the club in 2nd Division League was bought by Badr Hormozgan.
</item 62>

<item 63>
Fed Cup
Fed Cup is the premier international team competition in women's tennis, launched in 1963 to celebrate the 50th anniversary of the International Tennis
Federation (ITF). The competition was known as the Federation Cup until 1995. The Fed Cup is the world's largest annual women's international team sports
competition in terms of the number of nations that compete. The current Fed Cup Chairperson is Katrina Adams.
</item 63>

<item 64>
Zeferino Martins
Zeferino Martins, also known as Ze Martins (born September 5, 1985) is an East Timorese footballer who plays as midfielder for Ad. Dili Oeste and the
Timor-Leste national team.
</item 64>

<item 65>
ISO 3166-2:JM
ISO 3166-2:JM is the entry for Jamaica in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 65>

<item 66>
Honour Gombami
Honour Gombami (born 9 January 1983, in Gwanda) is a Zimbabwean football player. He is a member of the Zimbabwe national football team.
</item 66>

<item 67>
In Plenty and In Time of Need
``In Plenty and In Time of Need ''is the national anthem of the country of Barbados. It was written by Irving Burgie (1926 --) and was composed by C. Van Roland
Edwards (1912 -- 1985). As one part of the West Indies Federation from 1958 -- 1962, Barbados' anthem was supposed to be Forged from the Love of Liberty (which
is currently the national anthem of Trinidad and Tobago), however the current anthem was created with Barbados' moves toward full independence. This song was
then adopted by Barbados when it became independent in 1966.
</item 67>

<item 68>
Vermont Lady Voltage
Vermont Lady Voltage was a professional American women’s soccer team, founded in 2005, which is a member of the United Soccer Leagues W-League. Voltage played
in the Northern Division of the Central Conference. They play their home games at the Collins-Perley Sports Complex in the city of St. Albans, Vermont, 27 miles
north of the state's largest city, Burlington. The team's colors are black and white, and gold and blue. The team was a sister organization of the men's Vermont
Voltage team, which plays in the USL Premier Development League.
</item 68>

<item 69>
Montreal Impact
The Montreal Impact () is a Canadian professional soccer team based in Montreal, Quebec. The Impact competes as a member of the Eastern Conference in Major
League Soccer (MLS). The team began play in 2012 as an expansion team of the league, being the league's third Canadian club, and replaced the North American
Soccer League team of the same name.
</item 69>

<item 70>
Premier League
Premier League Founded 20 February 1992 Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number of teams 20 Level on pyramid
Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA Champions League UEFA Europa League
Current champions Chelsea (5th title) (2016 -- 17) Most championships Manchester United (13 titles) TV partners Sky Sports and BT Sport (live matches) Sky
Sports and BBC (highlights) Website premierleague.com 2017 -- 18 Premier League
</item 70>

<item 71>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 71>

<item 72>
Khaled Al Zakiba
Khaled Al Zakiba is Qatari footballer who is a defender for Muaither . He is a member of the Qatar national football team.
</item 72>

<item 73>
Dominican Republic
The Dominican Republic (Spanish: República Dominicana (reˈpuβliˌka ðoˌminiˈkana)) is a country located in the island of Hispaniola, in the Greater Antilles
archipelago of the Caribbean region. It occupies the eastern five - eighths of the island, which it shares with the nation of Haiti, making Hispaniola one of
two Caribbean islands, along with Saint Martin, that are shared by two countries. The Dominican Republic is the second - largest Caribbean nation by area (after
Cuba) at 48,445 square kilometers (18,705 sq mi), and third by population with approximately 10 million people, of which approximately three million live in the
metropolitan area of Santo Domingo, the capital city.
</item 73>

<item 74>
Soccer in the United States
Soccer in the United States is governed by the United States Soccer Federation. The organization governs most levels of soccer in the country, including the
national teams, professional leagues, and the amateur game with the exception of colleges and high schools. As of May 2015, over 24.4 million people play soccer
in the United States. In 2017, Gallup reported that soccer was the third-most played team sport in the U.S., behind only basketball and American football. The
popularity of the sport in the U.S. has been growing since the 1960s and 1970s, and received a significant boost when the United States hosted the 1994 FIFA
World Cup and 1999 FIFA Women's World Cup. It is the fourth most popular sport in the United States behind American football, baseball and basketball, and is
the second fastest growing sport in America, surpassed only by lacrosse.
</item 74>

<item 75>
Everton F.C.
Formed in 1878, Everton were founding members of The Football League in 1888 and won their first league championship two seasons later. Following four league
titles and two FA Cup wins, Everton experienced a lull in the immediate post World War Two period until a revival in the 1960s which saw the club win two league
championships and an FA Cup. The mid-1980s represented their most recent period of sustained success, with two League Championship successes, an FA Cup, and the
1985 European Cup Winners' Cup. The club's most recent major trophy was the 1995 FA Cup. The club's supporters are known as Evertonians.
</item 75>

<item 76>
Jesus Paesch
Jesus Paesch (born 10 September 1986) is a football (soccer) player and member of the Aruba national football team. He has 2 caps for national team.
</item 76>

<item 77>
Father of the Nation
In postcolonial Africa, "father of the nation" was a title used by many leaders both to refer to their role in the independence movement as a source of
legitimacy, and to use paternalist symbolism as a source of continued popularity. On Joseph Stalin's seventieth birthday in 1949, he was bestowed with the title
"Father of Nations" for his establishment of "people's democracies" in countries occupied by the USSR after World War II.The title "Father of the Nation" is
sometimes politically contested. The 1972 Constitution of Bangladesh declared Sheikh Mujibur Rahman to be "father of the nation". The BNP government removed
this in 2004, to the protests of the oppostition Awami League, led by Rahman's daughter Sheikh Hasina. A motion in the Parliament of Slovakia to proclaim
controversial pre-war leader Andrej Hlinka "father of the nation" barely failed in September 2007.
</item 77>

<item 78>
England national football team
The motif of the England national football team has three lions passant guardant, the emblem of King Richard I, who reigned from 1189 to 1199. The lions, often
blue, have had minor changes to colour and appearance. Initially topped by a crown, this was removed in 1949 when the FA was given an official coat of arms by
the College of Arms; this introduced ten Tudor roses, one for each of the regional branches of the FA. Since 2003, England top their logo with a star to
recognise their World Cup win in 1966; this was first embroidered onto the left sleeve of the home kit, and a year later was moved to its current position,
first on the away shirt.
</item 78>

<item 79>
Humanitarian civic assistance activities
In the United States Department of Defense, Humanitarian Civic Assistance (HCA) is relief and development activities that take place in the context of an
overseas military exercise, training or operation. Under the HCA program, U.S. military personnel participating in overseas deployments carry out humanitarian
activities such as road and school construction, vaccination of children and animals, and well-digging. HCA programs are often executed with the involvement of
host-country civilian and military personnel. U.S. National Guard or reserve units are involved in many HCA activities.
</item 79>

<item 80>
Naji Shushan
Naji Shushan (; born January 14, 1981 in Tripoli, Libya) is a Libyan football defender currently playing for Alahly. He was a member of the Libya national
football team.
</item 80>

<item 81>
Internet Society
The Internet Society (ISOC) is an American nonprofit organization founded in 1992 to provide leadership in Internet-related standards, education, access, and
policy. Its mission is "to promote the open development, evolution and use of the Internet for the benefit of all people throughout the world".
</item 81>

<item 82>
United States men's national soccer team
In the 2009 Confederations Cup, they eliminated top - ranked Spain in the semi-finals before losing to Brazil in the final, their only appearance in a final.
The team failed to qualify for the 2018 World Cup, having been eliminated in continental qualifying, ending the streak of consecutive World Cups at seven.
</item 82>

<item 83>
ISO 3166-2:DM
ISO 3166-2:DM is the entry for Dominica in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 83>

<item 84>
University of Miami
University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years
ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost
Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S.
Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis
Website www.miami.edu
</item 84>

<item 85>
National Renaissance Party (Dominican Republic)
The National Renaissance Party () is a minor political party in the Dominican Republic. It first contested national elections in 1994, when it failed to win a
seat. They again failed to win a seat in 1998, whilst their candidate received less than 1% of the vote in the 2000 presidential elections. For the 2002
elections it was part of the victorious Dominican Revolutionary Party-led alliance. It ran alone in the 2006 elections, but received only 0.1% of the national
vote, failing to win a seat.
</item 85>

<item 86>
History of Indian football
Football was introduced to India by British soldiers in the mid-nineteenth century. It spread because of the efforts of Nagendra Prasad Sarbadhikari. In 1888
the Durand Cup was founded by then India's Foreign Secretary, Mortimer Durand at Simla, India. The Durand Cup is the third oldest football competition behind
the FA Cup and the Scottish Cup. It was initiated, as a recreation for British troops stationed in India. Royal Scots Fusiliers won the first edition of the cup
by beating Highland Light Infantry 2 -- 1 in the Final. In 1893 the IFA Shield was founded as the fourth oldest trophy in the world. Calcutta, then capital of
British India, soon became the hub of Indian football. Sarada FC was the oldest Indian football club.
</item 86>

<item 87>
Forged from the Love of Liberty
Patrick S. Castagne composed the words and music of the National Anthem in 1962. Mr Castagne, a renowned West Indian songwriter, was employed at the Trinidad
and Tobago Commission in London. One of his compositions, called ``A Song for the Islands ''or A Song for Federation, was submitted to the West Indies
Federation as a possible anthem.
</item 87>

<item 88>
HOSA (organization)
HOSA - Future Health Professionals, formerly known as Health Occupations Students of America (HOSA), is a national career and technical student organization
endorsed by the U.S. Department of Education and the Health Science Technology Education Division of ACTE. HOSA is composed of middle school, secondary, and
post secondary / collegiate students, along with professional, alumni, and honorary members. It is headquartered in Southlake, Texas, and is the largest student
organization which prepares students to enter the healthcare field.
</item 88>

<item 89>
United States men's national basketball team
United States 2019 FIBA World Cup FIBA ranking 1 (28 February 2018) Joined FIBA 1934 FIBA zone FIBA Americas National federation USA Basketball Coach Jeff Van
Gundy: FIBA AmeriCup FIBA World Cup Qualifiers Gregg Popovich: FIBA World Cup Olympic Games Nickname (s) Team USA Olympic Games Appearances 18 Medals Gold:
(1936, 1948, 1952, 1956, 1960, 1964, 1968, 1976, 1984, 1992, 1996, 2000, 2008, 2012, 2016) Silver: (1972) Bronze: (1988, 2004) FIBA World Cup Appearances 17
Medals Gold: (1954, 1986, 1994, 2010, 2014) Silver: (1950, 1959, 1982) Bronze: (1974, 1990, 1998,
</item 89>

<item 90>
Nestor Morales Stadium
Nestor Morales Stadium is a baseball stadium in Humacao, Puerto Rico. The stadium, located at the Osvaldo Gil Bosch sports complex, is also used for soccer by
the Grises de Humacao double A baseball team and the Tornados de Humacao who play in the Puerto Rico Soccer League.
</item 90>

<item 91>
President of the International Olympic Committee
President of the International Olympic Committee Président du Comité international olympique Olympic rings Incumbent Thomas Bach since 10 September 2013
International Olympic Committee Style His Excellency Member of IOC Executive Board Residence Lausanne Palace Seat IOC Headquarters, Lausanne, Switzerland
Appointer IOC Session Elected by the IOC Members by secret ballot Term length Eight years Renewable once for four years Constituting instrument Olympic Charter
Formation 1894 First holder Demetrius Vikelas Website International Olympic Committee
</item 91>

<item 92>
Alain Gustave
Alain Gustave (born October 5, 1986) is a Haitian soccer player who currently plays for Sevilla FC Puerto Rico of the Puerto Rico Soccer League. He also plays
for the Haiti national football team.
</item 92>

<item 93>
Togo
Togo (), officially the Togolese Republic (), is a country in West Africa bordered by Ghana to the west, Benin to the east and Burkina Faso to the north. The
sovereign state extends south to the Gulf of Guinea, where its capital Lomé is located. Togo covers , making it one of the smallest countries in Africa, with a
population of approximately /1e6 round 1 million.
</item 93>

<item 94>
Ahmed Salah Hosny
Ahmed Salah Mohammed Hosny Hassan (born 11 July 1979) is a footballer from Egypt who played for VfB Stuttgart and the Egypt national football team. Recently,
Hosny turned to art since he has worked with Amr Diab and Mohamed Hamaki in composing songs in their music albums, and most recently he has played a role (Fu'ad
Hareedy) in the Egyptian series "Sharbat Looz" which has been premiered in the holy month of Ramadan (July 2012).
</item 94>

<item 95>
World Food Programme
World Food Programme World Food Programme WFP Headquarters in Rome Abbreviation WFP, PAM Formation 1961 Type UN Humanitarian Programme Legal status Active
Headquarters Rome, Italy Head David Beasley Website www.wfp.org
</item 95>

<item 96>
2026 FIFA World Cup
''Therefore, the 2026 World Cup could be hosted by one of the remaining four confederations: CONCACAF (North America; last hosted in 1994), CAF (Africa; last
hosted in 2010), CONMEBOL (South America; last hosted in 2014), or OFC (Oceania, never hosted before), or potentially by UEFA in case no bid from those four met
the requirements.
</item 96>

<item 97>
2018 FIFA World Cup
2018 FIFA World Cup Чемпионат мира по футболу FIFA 2018 Chempionat mira po futbolu FIFA 2018 2018 FIFA World Cup official logo Tournament details Host country
Russia Dates 14 June -- 15 July Teams 32 (from 5 confederations) Venue (s) 12 (in 11 host cities) Final positions Champions France (2nd title) Runners - up
Croatia Third place Belgium Fourth place England Tournament statistics Matches played 64 Goals scored 169 (2.64 per match) Attendance 3,031,768 (47,371 per
match) Top scorer (s) Harry Kane (6 goals) Best player (s) Luka Modrić Best young player Kylian Mbappé Best goalkeeper Thibaut Courtois Fair play award Spain ←
2014 2022 →
</item 97>

<item 98>
FIFA World Cup
FIFA World Cup Founded 1930; 88 years ago (1930) Region International (FIFA) Number of teams 32 (finals) 211 (eligible to enter qualification) Related
competitions FIFA Confederations Cup Current champions France (2nd title) Most successful team (s) Brazil (5 titles) Television broadcasters List of
broadcasters Website fifa.com/worldcup/
</item 98>

<item 99>
Mexico City
Association football is the country's most popular and most televised franchised sport. Its important venues in Mexico City include the Azteca Stadium, home to
the Mexico national football team and giants América, which can seat 91,653 fans, making it the biggest stadium in Latin America. The Olympic Stadium in Ciudad
Universitaria is home to the football club giants Universidad Nacional, with a seating capacity of over 52,000. The Estadio Azul, which seats 33,042 fans, is
near the World Trade Center Mexico City in the Nochebuena neighborhood, and is home to the giants Cruz Azul. The three teams are based in Mexico City and play
in the First Division; they are also part, with Guadalajara-based giants Club Deportivo Guadalajara, of Mexico's traditional "Big Four" (though recent years
have tended to erode the teams' leading status at least in standings). The country hosted the FIFA World Cup in 1970 and 1986, and Azteca Stadium is the first
stadium in World Cup history to host the final twice.
</item 99>

<item 100>
Hanover
Hannover 96 (nickname Die Roten or 'The Reds') is the top local football team that plays in the Bundesliga top division. Home games are played at the HDI-Arena,
which hosted matches in the 1974 and 2006 World Cups and the Euro 1988. Their reserve team Hannover 96 II plays in the fourth league. Their home games were
played in the traditional Eilenriedestadium till they moved to the HDI Arena due to DFL directives. Arminia Hannover is another very traditional soccer team in
Hanover that has played in the first league for years and plays now in the Niedersachsen-West Liga (Lower Saxony League West). Home matches are played in the
Rudolf-Kalweit-Stadium.
</item 100>
=== END ITEM id=1d13964109c7749a ===

=== ITEM id=c1abff100d78fe59 ===
Gold sentences and facts:
Sentence 0: The LeMat revolver was a. 42 or. 36 caliber cap & ball black powder revolver invented by Jean Alexandre LeMat of New Orleans, which featured an unusual secondary 20 gauge smooth - bore barrel capable of firing buckshot. It saw service with the armed forces of the Confederate States of America during the American Civil War of 1861 -- 65 and the Army of the Government of National Defense during the Franco - Prussian War.
  Fact 0.0: The LeMat revolver was a .42 or .36 caliber cap & ball black powder revolver.
  Fact 0.1: The LeMat revolver was invented by Jean Alexandre LeMat of New Orleans.
  Fact 0.2: The LeMat revolver featured an unusual secondary 20 gauge smooth-bore barrel.
  Fact 0.3: The secondary 20 gauge smooth-bore barrel of the LeMat revolver is capable of firing buckshot.
  Fact 0.4: The LeMat revolver saw service with the armed forces of the Confederate States of America during the American Civil War of 1861-65.
  Fact 0.5: The LeMat revolver saw service with the Army of the Government of National Defense during the Franco-Prussian War.
Sentence 1: Riders of the Purple Sage is a 1996 TV-movie based on the Western novel by Zane Grey, directed by Charles Haid, adapted by Gil Dennis, and starring Ed Harris as Lassiter and Amy Madigan as Jane Withersteen. This TNT Original Production is the fifth screen adaptation of Grey's novel across an eight-decade span.
  Fact 1.0: Riders of the Purple Sage is a 1996 TV-movie.
  Fact 1.1: Riders of the Purple Sage is based on the Western novel by Zane Grey.
  Fact 1.2: Riders of the Purple Sage was directed by Charles Haid.
  Fact 1.3: Riders of the Purple Sage was adapted by Gil Dennis.
  Fact 1.4: Ed Harris stars as Lassiter in Riders of the Purple Sage.
  Fact 1.5: Amy Madigan stars as Jane Withersteen in Riders of the Purple Sage.
  Fact 1.6: Riders of the Purple Sage is a TNT Original Production.
  Fact 1.7: Riders of the Purple Sage is the fifth screen adaptation of Zane Grey's novel.
  Fact 1.8: The screen adaptations of Zane Grey's novel span an eight-decade period.

Retrieved items:
<item 1>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 1>

<item 2>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 2>

<item 3>
Adam-12
The personal lives of Malloy and Reed come up on occasion, and are always tied into their duties. Malloy is a bachelor who has at least two girlfriends during
the course of the series (the last being Judy (Aneta Corsaut)), while Reed is married to a woman named Jean (played by several actresses including Kristin
Nelson) and later becomes a father.
</item 3>

<item 4>
Colt Walker
The 1847 Colt Walker was the largest and most powerful black powder repeating handgun ever made. It was created in the mid-1840s in a collaboration between
Texas Ranger Captain Samuel Hamilton Walker (1817 -- 47) and American firearms inventor Samuel Colt (1814 -- 62), building upon the earlier Colt Paterson
design. Walker wanted a handgun that was extremely powerful at close range.
</item 4>

<item 5>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 5>

<item 6>
Madison James
Madison James Days of our Lives character Portrayed by Sarah Joy Brown Duration 2011 -- 12 First appearance October 4, 2011 (2011 - 10 - 04) Last appearance
August 15, 2012 (2012 - 08 - 15) Created by Marlene Clark Poulter and Darrell Ray Thomas, Jr. Introduced by Ken Corday, Noel Maxam and Greg Meng Classification
Former, regular Profile Other names Madison McEntyre Occupation CEO of Mad World Cosmetics Residence Deceased show Family Siblings Becky (sister) Spouse Ian
McAllister
</item 6>

<item 7>
Shooter (TV series)
Shooter Promo art Genre Drama Action Thriller Based on Point of Impact by Stephen Hunter Developed by John Hlavin Starring Ryan Phillippe Shantel VanSanten
Cynthia Addai - Robinson Eddie McClintock Omar Epps Josh Stewart Gerald McRaney Composer (s) Bobby Krlic Country of origin United States Original language (s)
English No. of seasons No. of episodes 31 (list of episodes) Production Executive producer (s) Lorenzo di Bonaventura John Hlavin Stephen Levinson Mark Wahlberg
Producer (s) Ryan Phillippe Production location (s) Vancouver, British Columbia Santa Clarita, California Cinematography Michael Eley Jamie Reynoso Editor (s)
Gary D. Roach William Yeh Amy McGrath Zack Arnold Production company (s) Leverage Entertainment Closest to the Hole Productions Universal Cable Productions
Paramount Television Distributor NBCUniversal Television Distribution CBS Television Distribution Release Original network USA Network Original release November
15, 2016 (2016 - 11 - 15) -- September 13, 2018 (2018 - 09 - 13) External links Website
</item 7>

<item 8>
Beth Greene
Beth Greene is a fictional character from the American horror drama television series The Walking Dead, created by season two showrunner Glen Mazzara, and
portrayed by Emily Kinney. She is the daughter of veterinarian and farmer Hershel Greene and the younger half - sister of Maggie. The character has no specific
counterpart in the comic book series on which the show is based.
</item 8>

<item 9>
Westworld (TV series)
Nolan and Joy serve as executive producers, along with J.J. Abrams, Jerry Weintraub, and Bryan Burk. The first season was broadcast between October 2 and
December 4, 2016; it comprised ten episodes. In November 2016, HBO renewed the series for a ten - episode second season, which was broadcast from April 22 to
June 24, 2018. Westworld's debut on HBO had the network's highest viewership ratings for a premiere since the first episode of True Detective in 2014. Moreover,
the series ranks as the most - watched first season of any HBO original series. On May 1, 2018, Westworld was renewed for a third season.
</item 9>

<item 10>
Don Draper
Don Draper Mad Men character Jon Hamm as Don Draper First appearance ``Smoke Gets in Your Eyes ''(1.01) Last appearance`` Person to Person'' (7.14) Created by
Matthew Weiner Portrayed by Jon Hamm Brandon Killham (Young Dick Whitman) Information Full name Donald Francis Draper Nickname (s) Don, Dick Aliases Richard
Whitman (birth name) Occupation Senior Partner and Creative Director, Sterling Cooper & Partners (season 6 -- present; End of Season 7 Part 1 for Creative
Director) Founding Partner, Sterling Cooper Draper Pryce (seasons 4 -- 6) Creative Director, Sterling Cooper (seasons 1 -- 3) Family Archibald Whitman
Evangeline Abigail Whitman (stepmother) Uncle Mac (stepfather) Spouse (s) Megan Calvet (1965 -- 1970) Betty Hofstadt (1953 -- 1964) Anna M. Draper (widow of
real Don Draper, div. 1953) Children Sally Beth Draper (daughter) Robert ``Bobby ''Draper (son) Eugene Scott Draper (son) Relatives Adam Whitman (half brother)
</item 10>
=== END ITEM id=c1abff100d78fe59 ===
