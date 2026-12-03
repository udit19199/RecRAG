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

This file has 4 items.

=== ITEM id=2d2cb88764cee3e8 ===
Gold sentences and facts:
Sentence 0: The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
  Fact 0.0: Marchese Camillo Serafini held the post of Governor of Vatican City from the foundation of the state in 1929 until his death in 1952.
  Fact 0.1: No successor was appointed to the post of Governor of Vatican City.
  Fact 0.2: The post of Governor of Vatican City was not mentioned in the Fundamental Law of Vatican City State.
  Fact 0.3: Pope John Paul II issued the Fundamental Law of Vatican City State on 26 November 2000.
  Fact 0.4: The Fundamental Law of Vatican City State entered into force on 22 February 2001.
Sentence 1: Pacem in terris () was a papal encyclical issued by Pope John XXIII on 11 April 1963 on the rights and obligations of individuals and of the state, as well as the proper relations between states. It emphasized human dignity and equality among all people, and made mention of issues such as the rights of women, nuclear non-proliferation, and the United Nations, all of which it endorsed. It was the last encyclical drafted by John XXIII, who had been diagnosed with cancer in September 1962 and died two months after the encyclical's completion. Biographer Peter Hebblethwaite called it Pope John's "last will and testament". Published on Holy Thursday, the Pope called it his "Easter gift".
  Fact 1.0: Pacem in terris was a papal encyclical issued by Pope John XXIII on 11 April 1963.
  Fact 1.1: Pacem in terris concerned the rights and obligations of individuals and of the state, as well as the proper relations between states.
  Fact 1.2: Pacem in terris emphasized human dignity and equality among all people.
  Fact 1.3: Pacem in terris made mention of issues such as the rights of women, nuclear non-proliferation, and the United Nations.
  Fact 1.4: Pacem in terris endorsed the issues it mentioned.
  Fact 1.5: Pacem in terris was the last encyclical drafted by John XXIII.
  Fact 1.6: John XXIII had been diagnosed with cancer in September 1962.
  Fact 1.7: John XXIII died two months after the completion of Pacem in terris.
  Fact 1.8: Biographer Peter Hebblethwaite called Pacem in terris Pope John's "last will and testament".
  Fact 1.9: Pacem in terris was published on Holy Thursday.
  Fact 1.10: The Pope called Pacem in terris his "Easter gift".
Sentence 2: Pope John XXIII (25 November 1881 – 3 June 1963) and Pope John Paul II (18 May 1920 – 2 April 2005) reigned as popes of the Roman Catholic Church and the sovereigns of Vatican City (respectively from 1958 to 1963 and 1978 to 2005). Their canonizations were held on 27 April 2014. The decision to canonize was made official by Pope Francis on 5 July 2013 following the recognition of a miracle attributed to the intercession of John Paul II, while John XXIII was canonized for his merits of opening the Second Vatican Council. The date of the canonization was assigned on 30 September 2013.
  Fact 2.0: Pope John XXIII (25 November 1881 – 3 June 1963) reigned as pope of the Roman Catholic Church and sovereign of Vatican City from 1958 to 1963.
  Fact 2.1: Pope John Paul II (18 May 1920 – 2 April 2005) reigned as pope of the Roman Catholic Church and sovereign of Vatican City from 1978 to 2005.
  Fact 2.2: The canonizations of Pope John XXIII and Pope John Paul II were held on 27 April 2014.
  Fact 2.3: Pope Francis made the decision to canonize official on 5 July 2013.
  Fact 2.4: The canonization decision followed the recognition of a miracle attributed to the intercession of John Paul II.
  Fact 2.5: John XXIII was canonized for his merits of opening the Second Vatican Council.
  Fact 2.6: The date of the canonization was assigned on 30 September 2013.

Retrieved items:
<item 1>
Pacem in terris
Pacem in terris () was a papal encyclical issued by Pope John XXIII on 11 April 1963 on the rights and obligations of individuals and of the state, as well as
the proper relations between states. It emphasized human dignity and equality among all people, and made mention of issues such as the rights of women, nuclear
non-proliferation, and the United Nations, all of which it endorsed. It was the last encyclical drafted by John XXIII, who had been diagnosed with cancer in
September 1962 and died two months after the encyclical's completion. Biographer Peter Hebblethwaite called it Pope John's "last will and testament". Published
on Holy Thursday, the Pope called it his "Easter gift".
</item 1>

<item 2>
Raffaele di Paco
Raffaele di Paco (6 July 1908–21 May 1996) was an Italian road racing cyclist, who won five stages in the 1931 Tour de France four stages in the 1932 Tour de
France and two stages in the 1935 Tour de France, and wore the yellow jersey for a total of four days in 1931. One of these, after stage 5, he shared the lead
with Charles Pélissier. Di Paco was born and died in Fauglia, Tuscany.
</item 2>

<item 3>
Pope Paul VI
In December 2013, Vatican officials approved a supposed miracle that was attributed to the intercession of the late pontiff which was the curing of an unborn
child in California, U.S.A in the 1990s. It was expected that Pope Francis would approve the miracle in the near future, thus, warranting the beatification of
the late pontiff. In February 2014, it was reported that the consulting Vatican theologians to the Congregation for the Causes of Saints recognized the miracle
attributed to the late pontiff.
</item 3>

<item 4>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 4>

<item 5>
Julio Terrazas Sandoval
Julio Terrazas Sandoval (March 7, 1936 – December 9, 2015) was a Cardinal Priest and Archbishop Emeritus of the Roman Catholic Archdiocese of Santa Cruz de la
Sierra in the Roman Catholic Church.
</item 5>

<item 6>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 6>

<item 7>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 7>

<item 8>
Paco Godia
Francisco Godia Sales, better known as Paco Godia (21 March 1921 – 28 November 1990) was a racing driver from Barcelona, Spain. He drove intermittently in
Formula One between and , participating in 14 World Championship Grands Prix and numerous non-Championship races.
</item 8>

<item 9>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 9>

<item 10>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 10>
=== END ITEM id=2d2cb88764cee3e8 ===

=== ITEM id=ca7b65b46cca67fa ===
Gold sentences and facts:
Sentence 0: Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also remains an issue between Bangladesh and Myanmar.
  Fact 0.0: Myanmar has received extensive military aid from China in the past.
  Fact 0.1: Myanmar has been a member of ASEAN since 1997.
  Fact 0.2: Myanmar gave up its turn to hold the ASEAN chair and host the ASEAN Summit in 2006.
  Fact 0.3: Myanmar chaired the ASEAN forum and hosted the ASEAN summit in 2014.
  Fact 0.4: In November 2008, Myanmar's political situation with neighbouring Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal.
  Fact 0.5: Controversy surrounding the Rohingya population remains an issue between Bangladesh and Myanmar.
Sentence 1: A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
  Fact 1.0: A Don is a village in south-eastern Laos near the border with Vietnam.
  Fact 1.1: A Don is located in Kaleum District.
  Fact 1.2: A Don is located in Sekong Province.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 2.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 2.3: Myanmar lies to the southeast of the Himalayas.
  Fact 2.4: Myanmar has the Bay of Bengal to its west.
  Fact 2.5: Myanmar has the Andaman Sea to its south.
  Fact 2.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 3.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 3.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 3.2: The final tournament hosts Thailand had automatically qualified for the final tournament.

Retrieved items:
<item 1>
Brunei
Brunei ( ), officially the Nation of Brunei, the Abode of Peace (, Jawi: ), is a country located on the north coast of the island of Borneo in Southeast Asia.
Apart from its coastline with the South China Sea, the country is completely surrounded by the Malaysian state of Sarawak. It is separated into two parts by the
Sarawak district of Limbang. Brunei is the only sovereign state completely on the island of Borneo; the remainder of the island's territory is divided between
the nations of Malaysia and Indonesia. Brunei's population was in .
</item 1>

<item 2>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 2>

<item 3>
Embassy of the Philippines, Bandar Seri Begawan
The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei. Opened in 1984
after Brunei gained independence from the United Kingdom, it is currently located in the Diplomatic Enclave of Bandar Seri Begawan, behind the offices of the
country's Ministry of Culture, Youth and Sports.
</item 3>

<item 4>
2018 FIFA World Cup
The 2018 FIFA World Cup will be the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is scheduled to take place in Russia from 14 June to 15 July 2018, after the country was awarded the hosting rights on 2 December 2010.
This will be the first World Cup held in Europe since 2006; all but one of the stadium venues are in European Russia, west of the Ural Mountains to keep travel
time manageable.
</item 4>

<item 5>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 5>

<item 6>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 6>

<item 7>
Myanmar
Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN
chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring
Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also
remains an issue between Bangladesh and Myanmar.
</item 7>

<item 8>
2009 FIFA Beach Soccer World Cup
The 2009 FIFA Beach Soccer World Cup was the fifth edition of the FIFA Beach Soccer World Cup, governed by FIFA. Previous editions before 2005 were not governed
by FIFA and were held under the title "Beach Soccer World Championships". Overall, this was the fifteenth edition of the World Cup since its establishment in
1995. It took place in Dubai, the United Arab Emirates, the second tournament to take place outside Brazil and the last tournament to take place on an annual
basis, between 16 November and 22 November 2009. The winners of the tournament were Brazil, who won their fourth consecutive FIFA Beach Soccer World Cup title
and their thirteenth title overall.
</item 8>

<item 9>
Southeast Asia
The climate in Southeast Asia is mainly tropical–hot and humid all year round with plentiful rainfall. Northern Vietnam and the Myanmar Himalayas are the only
regions in Southeast Asia that feature a subtropical climate, which has a cold winter with snow. The majority of Southeast Asia has a wet and dry season caused
by seasonal shift in winds or monsoon. The tropical rain belt causes additional rainfall during the monsoon season. The rain forest is the second largest on
earth (with the Amazon being the largest). An exception to this type of climate and vegetation is the mountain areas in the northern region, where high
altitudes lead to milder temperatures and drier landscape. Other parts fall out of this climate because they are desert like.
</item 9>

<item 10>
Assam Football Association
Assam Football Association was formed in 1951, but the game of football has been played since before independence of India. The game of Football was introduced
by and an institution and some individual persons. It is affiliated to the All India Football Federation, Assam council of sports and Assam Olympic association.
The association controls men and women football game in the state of Assam. The game of football is very much popular in the four district viz. Dibrugarh,
Kokrajhar, Karbi Anglong and Dima Hasao. The team of Association member is four years. The Nature of election of office bearers is based on the affiliated
district units of football to Assam Football Association.
</item 10>

<item 11>
Myanmar
In 1988, unrest over economic mismanagement and political oppression by the government led to widespread pro-democracy demonstrations throughout the country
known as the 8888 Uprising. Security forces killed thousands of demonstrators, and General Saw Maung staged a coup d'état and formed the State Law and Order
Restoration Council (SLORC). In 1989, SLORC declared martial law after widespread protests. The military government finalised plans for People's Assembly
elections on 31 May 1989. SLORC changed the country's official English name from the "Socialist Republic of the Union of Burma" to the "Union of Myanmar" in
1989.
</item 11>

<item 12>
United Nations Security Council Resolution 1264
United Nations Security Council resolution 1264, adopted unanimously on 15 September 1999, after recalling previous resolutions on East Timor (Timor-Leste), the
Council authorised the establishment of the multinational International Force for East Timor (INTERFET) to restore peace and security in the territory,
facilitate humanitarian assistance and protect the United Nations Mission in East Timor (UNAMET).
</item 12>

<item 13>
Switzerland
Swiss are fans of football and the national team is nicknamed the 'Nati'. The headquarters of the sport's governing body, the International Federation of
Association Football (FIFA), is located in Zürich. Switzerland hosted the 1954 FIFA World Cup, and was the joint host, with Austria, of the Euro 2008
tournament. The Swiss Super League is the nation's professional club league. For the Brasil 2014 World Cup finals tournament, the country's German-speaking
cantons will be closely monitored by local police forces to prevent celebrations beyond one hour after matches end. Europe's highest football pitch, at 2,000
metres (6,600 ft) above sea level, is located in Switzerland and is named the Ottmar Hitzfeld Stadium.
</item 13>

<item 14>
2018 Commonwealth Games
More than 4,400 athletes including 300 para-athletes from 71 Commonwealth Games Associations took part in the event. The Gambia which withdrew its membership
from the Commonwealth of Nations and Commonwealth Games Federation in 2013, was readmitted on 31 March 2018 and participated in the event. With 275 sets of
medals, the games featured 19 Commonwealth sports, including beach volleyball, para triathlon and women's rugby sevens. These sporting events took place at 14
venues in the host city, two venues in Brisbane and one venue each in Cairns and Townsville.
</item 14>

<item 15>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 15>

<item 16>
2018 FIFA World Cup
The 2018 FIFA World Cup will be the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is scheduled to take place in Russia from 14 June to 15 July 2018, after the country was awarded the hosting rights on 2 December 2010.
This will be the first World Cup held in Europe since the 2006 tournament in Germany; all but one of the stadium venues are in European Russia, west of the Ural
Mountains, to keep travel time manageable.
</item 16>

<item 17>
2018 Asia Cup
Originally, the tournament was scheduled to be played in India. It was moved to the United Arab Emirates, following ongoing political tensions between India and
Pakistan.
</item 17>

<item 18>
2015 Copa América
Originally, it was to be hosted by Brazil, as suggested by the Brazilian Football Confederation (CBF) in February 2011 due to CONMEBOL's rotation policy of
tournaments being held in alphabetical order. However, due to the organization of the 2013 FIFA Confederations Cup, 2014 FIFA World Cup and the 2016 Summer
Olympics in that country, Brazil decided against also hosting the Copa América. CONMEBOL’s president Nicolas Leoz had mentioned the possibility of the
tournament being organized in Mexico (despite this country not being a member of CONMEBOL) as part of the federation's centenary celebrations. Brazil and
Chile's Football Federations discussed the idea of swapping around the order of being hosts of the 2015 and 2019 tournaments. The swap was made official in May
2012.
</item 18>

<item 19>
2016 FIFA Club World Cup
The 2016 FIFA Club World Cup (officially known as the FIFA Club World Cup Japan 2016 presented by Alibaba YunOS Auto for sponsorship reasons) was the 13th
edition of the FIFA Club World Cup, a FIFA - organised international club football tournament between the champion clubs from each of the six continental
confederations, as well as the national league champion from the host country. The tournament was hosted by Japan. Real Madrid won their second Club World Cup,
defeating hosts Kashima Antlers in the final.
</item 19>

<item 20>
Sarawak Stadium
It was built in 1995 for the 1997 FIFA World Youth Championship. The stadium is adjacent to the old stadium, the Sarawak State Stadium (Stadium Negeri) that was
previously used to stage various tournaments and championship.
</item 20>

<item 21>
2001 World Men's Handball Championship
The 2001 World Men's Handball Championship took place in France from 23 January to 4 February 2001. It was the 17th edition of the World Championship in team
handball and the hosts won the championship.
</item 21>

<item 22>
Myanmar
For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the
world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human
rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government
was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the
government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and
has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya
minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military
rule.
</item 22>

<item 23>
2014 Thai League Cup
The Thai League Cup is a knock-out football tournament played in Thai sport. Some games are played as a single match, others are played as two-legged contests.
The 2014 Thai League Cup kicked off on 1 February 2014 with the Bangkok & field regional qualifiers. The Thai League Cup has been readmitted back into Thai
football after a 10-year absence. The Thai League Cup is sponsored by Toyota thus naming it Toyota League Cup. The prize money for this prestigious award is
said to be around 5 million baht and the runners-up will be netting 1 million baht.
</item 23>

<item 24>
2008 Summer Olympics torch relay
Thailand: The April 18 relay through Bangkok was the Olympic flame's first visit to Thailand. The relay covered just over 10 km, and included Bangkok's
Chinatown. The torch was carried past Democracy Monument, Chitralada Palace and a number of other city landmarks. M.R. Narisa Chakrabongse, Green World
Foundation (GWF) chairwoman, withdrew from the torch-running ceremony, protesting against China's actions in Tibet. Several hundred protesters were present,
along with Olympic supporters. Thai authorities threatened to arrest foreign protesters and ban them from future entry into Thailand. A coalition of Thai human
rights groups announced that it would organise a "small demonstration" during the relay, and several hundred people did indeed take part in protests, facing
Beijing supporters. Intended torchbearer Mom Rajawongse Narissara Chakrabongse boycotted the relay, to protest against China's actions in Tibet. In Bangkok,
students told the media that the Chinese Embassy provided them with transportation and gave them shirts to wear.
</item 24>

<item 25>
2018 FIFA World Cup
The 2018 FIFA World Cup is the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is currently ongoing in Russia starting from 14 June and will end with the final match on 15 July 2018. The country was awarded the
hosting rights on 2 December 2010.
</item 25>

<item 26>
Singapore FA Cup
After the Singapore Cup and League Cup, the Singapore FA Cup is the next major cup competition in Singapore. For a number of years, the FA Cup was solely
restricted to NFL Clubs. In 2006, S.League clubs were once again allowed in the competition, but were only permitted to field their developmental Prime League
teams. The team matchups were drawn out of a hat against one another for the initial 2006 and 2007 seasons before being seeded into two groups after 2008.
</item 26>

<item 27>
2026 FIFA World Cup
''Therefore, the 2026 World Cup could be hosted by one of the remaining four confederations: CONCACAF (North America; last hosted in 1994), CAF (Africa; last
hosted in 2010), CONMEBOL (South America; last hosted in 2014), or OFC (Oceania, never hosted before), or potentially by UEFA in case no bid from those four met
the requirements.
</item 27>

<item 28>
Australian Open
The Australian Open is a tennis tournament held annually over the last fortnight of January in Melbourne, Australia. First held in 1905, the tournament is
chronologically the first of the four Grand Slam tennis events of the year -- the other three being the French Open, Wimbledon and the US Open. It features
men's and women's singles; men's, women's and mixed doubles and junior's championships; as well as wheelchair, legends and exhibition events. Prior to 1988 the
tournament had been played on grass courts, but since then two types of hardcourt surfaces have been used at Melbourne Park -- green coloured Rebound Ace up to
2007 and, afterwards, blue Plexicushion.
</item 28>

<item 29>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 29>

<item 30>
1986 FIFA World Cup
The 1986 FIFA World Cup, the 13th FIFA World Cup, was held in Mexico from 31 May to 29 June 1986. The tournament was the second to feature a 24 - team format.
With European nations not allowed to host after the previous World Cup in Spain, Colombia had been originally chosen to host the competition by FIFA but,
largely due to economic reasons, was not able to do so and officially resigned in 1982. Mexico was selected as the new host in May 1983. This was the third FIFA
World Cup tournament in succession that was hosted by a Hispanophonic country, after Spain in 1982, and Argentina in 1978.
</item 30>

<item 31>
2017 FIFA Confederations Cup
Russia was announced as the hosts on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in
four different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third
time the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six
winners of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 31>

<item 32>
2020 AFC U-23 Championship qualification
Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification
despite having automatically qualified for the final tournament.
</item 32>

<item 33>
2005 NATO Headquarters summit
The 2005 NATO Headquarters summit was a NATO summit held in the NATO Headquarters, Brussels, Belgium on February 22, 2005. During this summit, NATO leaders
reaffirmed their support for building stability in the Balkans, Afghanistan and Iraq, and commit to strengthening the partnership between NATO and the European
Union.
</item 33>

<item 34>
2026 FIFA World Cup
The FIFA Council went back and forth between 2013 and 2017 on limitations within hosting rotation based on the continental confederations. Originally, it was
set that bids to be host would not be allowed from countries belonging to confederations that hosted the two preceding tournaments. It was temporarily changed
to only prohibit countries belonging to the confederation that hosted the previous World Cup from bidding to host the following tournament, before the rule was
changed back to its prior state of two World Cups. However, the FIFA Council did make an exception to potentially grant eligibility to member associations of
the confederation of the second - to - last host of the FIFA World Cup in the event that none of the received bids fulfill the strict technical and financial
requirements. In March 2017, FIFA president Gianni Infantino confirmed that ``Europe (UEFA) and Asia (AFC) are excluded from the bidding following the selection
of Russia and Qatar in 2018 and 2022 respectively.
</item 34>

<item 35>
1958 Asian Games
A record total of 1,820 athletes representing 20 member nations of the Asian Games Federation participated in the Games. The number of participating countries
was also greatest in comparison to the first two editions of the Games.
</item 35>

<item 36>
APEC Vietnam 2006
APEC Vietnam 2006 was a series of political meetings held around Vietnam between the 21 member economies of the Asia-Pacific Economic Cooperation during 2006.
Various meetings were held across Vietnam in 2006. Leaders from all the member countries met from 18 to 19 November 2006 in Hanoi. Notable objectives that APEC
Vietnam 2006 aimed to achieve included advancing free trade and investments, enhancing human security and building stronger societies and a more dynamic and
harmonious community. The theme surrounding this APEC meeting was towards a dynamic community for sustainable development and prosperity.
</item 36>

<item 37>
A Doi
A Doi is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 37>

<item 38>
Sino-Indonesian Dual Nationality Treaty
The Sino-Indonesian Dual Nationality Treaty was a bilateral agreement between the People's Republic of China and the Republic of Indonesia that forced Chinese
Indonesians with dual nationality of both countries to choose citizenship of just one. It was signed by Zhou Enlai, Premier and Foreign Minister of China, and
Sunario, Foreign Minister of Indonesia, on 22 April 1955 during the Asian–African Conference in Bandung. Following ratification by both parties, the treaty came
into force on 20 January 1960 after an exchange of the instruments of ratification in Beijing.
</item 38>

<item 39>
Australia Day 2012 protests
The Australia Day Protests of 2012 began with a commemoration at the Aboriginal Tent Embassy in Canberra to mark its 40th Anniversary and culminated in a
security scare which saw the Prime Minister and Opposition Leader of Australia escorted from a nearby Canberra venue amidst rowdy protesters. The protesters had
been advised of the leaders' whereabouts and misinformed of a statement by the opposition leader in relation to the Tent Embassy by a union official who had
received information about Abbott's statement and whereabouts from the prime minister's office.
</item 39>

<item 40>
2017 FIFA Confederations Cup
Russia was announced as the host on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in four
different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third time
the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six winners
of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 40>

<item 41>
Exhibition game
However, from 1971 to 1975, NBA teams played preseason exhibitions against American Basketball Association teams. In the early days of the NBA, league clubs
sometimes challenged the legendary barnstorming Harlem Globetrotters, with mixed success. The NBA has played preseason games in Europe and Asia. In the 2006 and
2007 seasons, the NBA and the primary European club competition, the Euroleague, conducted a preseason tournament featuring two NBA teams and the finalists from
that year's Euroleague.[citation needed] In the 1998-99 and 2011-12 seasons, teams were limited to only two preseason games due to lockouts.
</item 41>

<item 42>
Myanmar
The impact of the post-election reforms has been observed in numerous areas, including ASEAN's approval of Myanmar's bid for the position of ASEAN chair in
2014; the visit by United States Secretary of State Hillary Clinton in December 2011 for the encouragement of further progress, which was the first visit by a
Secretary of State in more than fifty years, during which Clinton met with the Burmese president and former military commander Thein Sein, as well as opposition
leader Aung San Suu Kyi; and the participation of Aung San Suu Kyi's National League for Democracy (NLD) party in the 2012 by-elections, facilitated by the
government's abolition of the laws that previously barred the NLD. As of July 2013, about 100 political prisoners remain imprisoned, while conflict between the
Burmese Army and local insurgent groups continues.
</item 42>

<item 43>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 43>

<item 44>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 44>

<item 45>
1959 PAP prime ministerial election
This is the only Prime Ministerial Election in Singapore history. The People's Action Party Central Executive Committee met on the victory of the 1959
Singaporean general election to elect a Prime Minister. At the end of the election, Lee Kuan Yew won by a mere 1 vote, that was voted by the then party Chairman
Toh Chin Chye
</item 45>

<item 46>
Jeffrey Peterson
Philippines Society, a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice "Hank"
Greenberg. A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace and featured in a 2017
print publication.According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.
</item 46>

<item 47>
Constitution of Vietnam
The Constitution of the Socialist Republic of Vietnam () is the current constitution of Vietnam, adopted on 28 November 2013 by the Thirteenth National
Assembly, and took effect on 1 January 2014. It is the fourth constitution adopted by the Vietnamese government since the political reunification of the country
in 1976.
</item 47>

<item 48>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 48>

<item 49>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 49>

<item 50>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 50>
=== END ITEM id=ca7b65b46cca67fa ===

=== ITEM id=ba31f91e0fce7743 ===
Gold sentences and facts:
Sentence 0: In 2015, Roddick played for the Austin Aces in World Team Tennis. This was his eighth season in World Team Tennis and the fifth team for which he has played. He was also the 2015 Champion of the QQQ Champions Series; a feat that he repeated again in 2017.
  Fact 0.0: In 2015, Roddick played for the Austin Aces in World Team Tennis.
  Fact 0.1: The 2015 World Team Tennis season was Roddick's eighth season in World Team Tennis.
  Fact 0.2: The Austin Aces were the fifth team for which Roddick has played in World Team Tennis.
  Fact 0.3: Roddick was the 2015 Champion of the QQQ Champions Series.
  Fact 0.4: Roddick repeated the QQQ Champions Series title in 2017.
Sentence 1: The accompanying music video for "Suga Mama" was released to British music channels in April 2007. It was shot in black-and-white and was co-directed by Melina Matsoukas alongside Knowles for the B'Day Anthology Video Album, which was released the same month; "Suga Mama" was one of eight videos shot in two weeks for the video album. It begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar. She gets up and begins to pole dance. The remainder of the video presents Knowles dancing on top of a sugar cube, dancing with backing dancers whose faces are partially concealed, lying in a circle of light, and riding a mechanical bull. Knowles said she is meant to "slowly become a woman" during the video, adding "Well, a sexier woman – I'm always a woman."Knowles rehearsed the pole dancing using two ballet bars, which was when it was decided to add a pole above her head to form an arc. Though she is from Texas, she had never previously been on mechanical bull. There were no problems during warm-ups, but the man operating the bull during the video shoot programmed it to go faster, causing Knowles to fall off when she tried to perform tricks such as lifting up her foot, leaning back and turning around. To minimize the time Knowles spent on the bull, the director shot the sequence at twelve frames per second (see frame rate) and Knowles sang twice as quickly, but it wasn't until 4:00 am that they completed work.
  Fact 1.0: The music video for 'Suga Mama' was released to British music channels in April 2007.
  Fact 1.1: The music video for 'Suga Mama' was shot in black-and-white.
  Fact 1.2: The music video for 'Suga Mama' was co-directed by Melina Matsoukas alongside Knowles.
  Fact 1.3: The music video was made for the B'Day Anthology Video Album, which was released in April 2007.
  Fact 1.4: 'Suga Mama' was one of eight videos shot in two weeks for the B'Day Anthology Video Album.
  Fact 1.5: The video begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar.
  Fact 1.6: Knowles gets up and begins to pole dance.
  Fact 1.7: The remainder of the video presents Knowles dancing on top of a sugar cube.
  Fact 1.8: The remainder of the video presents Knowles dancing with backing dancers whose faces are partially concealed.
  Fact 1.9: The remainder of the video presents Knowles lying in a circle of light.
  Fact 1.10: The remainder of the video presents Knowles riding a mechanical bull.
  Fact 1.11: Knowles said she is meant to 'slowly become a woman' during the video.
  Fact 1.12: Knowles added, 'Well, a sexier woman – I'm always a woman.'
  Fact 1.13: Knowles rehearsed the pole dancing using two ballet bars.
  Fact 1.14: It was decided to add a pole above her head to form an arc during the rehearsal.
  Fact 1.15: Knowles is from Texas.
  Fact 1.16: Knowles had never previously been on a mechanical bull.
  Fact 1.17: There were no problems during warm-ups.
  Fact 1.18: The man operating the bull during the video shoot programmed it to go faster.
  Fact 1.19: Knowles fell off the bull when she tried to perform tricks such as lifting up her foot, leaning back and turning around.
  Fact 1.20: To minimize the time Knowles spent on the bull, the director shot the sequence at twelve frames per second.
  Fact 1.21: Knowles sang twice as quickly to minimize the time she spent on the bull.
  Fact 1.22: The work on the video was not completed until 4:00 am.
Sentence 2: The recorded history of Austin, Texas, began in the 1830s when Anglo - American settlers arrived in Central Texas. In 1837 settlers founded the village of Waterloo on the banks of the Colorado River, the first permanent settlement in the area. By 1839, Waterloo would adopt the name Austin and become the capital of the Republic of Texas.
  Fact 2.0: The recorded history of Austin, Texas, began in the 1830s when Anglo-American settlers arrived in Central Texas.
  Fact 2.1: In 1837, settlers founded the village of Waterloo on the banks of the Colorado River.
  Fact 2.2: Waterloo was the first permanent settlement in the area.
  Fact 2.3: By 1839, Waterloo adopted the name Austin.
  Fact 2.4: By 1839, Austin became the capital of the Republic of Texas.
Sentence 3: Andy Roddick beat Tomáš Berdych 7–5, 6–4 to win his first Masters 1000 event since 2006. It was his second title at the Sony Ericsson Open and his second title of 2010.
  Fact 3.0: Andy Roddick beat Tomáš Berdych 7–5, 6–4 to win his first Masters 1000 event since 2006.
  Fact 3.1: The Masters 1000 event was Roddick's second title at the Sony Ericsson Open.
  Fact 3.2: The Masters 1000 event was Roddick's second title of 2010.

Retrieved items:
<item 1>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 1>

<item 2>
Oklahoma City
Oklahoma City is the annual host of the Big 12 Baseball Tournament, the World Cup of Softball, and the annual NCAA Women's College World Series. The city has
held the 2005 NCAA Men's Basketball First and Second round and hosted the Big 12 Men's and Women's Basketball Tournaments in 2007 and 2009. The major
universities in the area – University of Oklahoma, Oklahoma City University, and Oklahoma State University – often schedule major basketball games and other
sporting events at Chesapeake Energy Arena and Chickasaw Bricktown Ballpark, although most home games are played at their campus stadiums.
</item 2>

<item 3>
2010 Sony Ericsson Open – Men's Singles
Andy Roddick beat Tomáš Berdych 7–5, 6–4 to win his first Masters 1000 event since 2006. It was his second title at the Sony Ericsson Open and his second title
of 2010.
</item 3>

<item 4>
US Open (tennis)
In 1978 the tournament moved from the West Side Tennis Club, Forest Hills, Queens to the larger USTA National Tennis Center in Flushing Meadows, Queens, three
miles to the north. In the process, the tournament switched the court surface from clay, used in the last three years at Forest Hills, to hard courts. Jimmy
Connors is the only individual to have won US Open singles titles on all three surfaces (grass, clay, hardcourt), while Chris Evert is the only woman to win on
two surfaces (clay, hardcourt). The US Open is the only Grand Slam tournament that has been played every year since its inception. During the 2006 US Open, the
complex was renamed the USTA Billie Jean King National Tennis Center in honor of four - time tournament champion and women's tennis pioneer Billie Jean King.
</item 4>

<item 5>
1990 US Open (tennis)
The 1990 US Open was a tennis tournament played on outdoor hard courts at the USTA National Tennis Center in New York City in the United States. It was the
110th edition of the US Open and was held from August 27 to September 9, 1990.
</item 5>

<item 6>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 6>

<item 7>
Oklahoma City
Oklahoma City was settled on April 22, 1889, when the area known as the "Unassigned Lands" was opened for settlement in an event known as "The Land Run". Some
10,000 homesteaders settled the area that would become the capital of Oklahoma. The town grew quickly; the population doubled between 1890 and 1900. Early
leaders of the development of the city included Anton Classen, John Shartel, Henry Overholser and James W. Maney.
</item 7>

<item 8>
US Open (tennis)
The US Open is held annually, starting on the last Monday in August, and lasting for two weeks into September, with the middle weekend coinciding with the Labor
Day holiday. The main tournament consists of five event championships: men's and women's singles, men's and women's doubles, and mixed doubles, with additional
tournaments for senior, junior, and wheelchair players. Since 1978, the tournament has been played on acrylic hard courts at the USTA Billie Jean King National
Tennis Center in Flushing Meadows -- Corona Park, Queens, New York City. The US Open is owned and organized by the United States Tennis Association (USTA), a
not - for - profit organization. Net proceeds from ticket sales, sponsorships, and television deals are used to promote the development of tennis in the United
States.
</item 8>

<item 9>
2017 US Open – Women's Singles
Women's Singles 2017 US Open Champion Sloane Stephens Runner - up Madison Keys Final score 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events Singles
men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2016 US Open 2018 →
</item 9>

<item 10>
2018 Wimbledon Championships
000,000 Surface Grass Location Church Road SW19, Wimbledon, London, United Kingdom Venue All England Lawn Tennis and Croquet Club Champions Men's Singles Novak
Djokovic Women's Singles Angelique Kerber Men's Doubles Mike Bryan / Jack Sock Women's Doubles Barbora Krejčíková / Kateřina Siniaková Mixed Doubles Alexander
Peya / Nicole Melichar Boys' Singles Tseng Chun - hsin Girls' Singles Iga Świątek Boys' Doubles Yankı Erel / Otto Virtanen Girls' Doubles Wang Xinyu / Wang Xiyu
Gentlemen's Invitation Doubles Tommy Haas / Mark Philippoussis Ladies' Invitation Doubles Kim Clijsters / Rennae Stubbs Senior Gentlemen's Invitation Doubles
Jonas Björkman / Todd Woodbridge Wheelchair Men's Singles Stefan Olsson Wheelchair Women's Singles Diede de Groot Wheelchair Men's Doubles Alfie Hewett / Gordon
Reid Wheelchair Women's Doubles Diede de Groot / Yui Kamiji Wheelchair Quad Doubles Andrew Lapthorne / David Wagner ← 2017 Wimbledon Championships 2019 →
</item 10>
=== END ITEM id=ba31f91e0fce7743 ===

=== ITEM id=88c26d80d433b838 ===
Gold sentences and facts:
Sentence 0: It starred John Thaw as Sergeant John Mann, a member of the Special Investigation Branch of the Royal Military Police and ran for two series and 26 episodes between 1964 and 1966. Other actors appearing in the series included Kenneth Colley, Keith Barron, Windsor Davies, David Battley and Allan Cuthbertson. The series was created by Jack Bell and employed a variety of writers including Roger Marshall, Troy Kennedy-Martin, Jeremy Paul, Robert Holles and Richard Harris.
  Fact 0.0: The series starred John Thaw as Sergeant John Mann.
  Fact 0.1: Sergeant John Mann was a member of the Special Investigation Branch of the Royal Military Police.
  Fact 0.2: The series ran for two series and 26 episodes.
  Fact 0.3: The series ran between 1964 and 1966.
  Fact 0.4: Kenneth Colley appeared in the series as another actor.
  Fact 0.5: Keith Barron appeared in the series as another actor.
  Fact 0.6: Windsor Davies appeared in the series as another actor.
  Fact 0.7: David Battley appeared in the series as another actor.
  Fact 0.8: Allan Cuthbertson appeared in the series as another actor.
  Fact 0.9: The series was created by Jack Bell.
  Fact 0.10: The series employed a variety of writers.
  Fact 0.11: Roger Marshall was a writer for the series.
  Fact 0.12: Troy Kennedy-Martin was a writer for the series.
  Fact 0.13: Jeremy Paul was a writer for the series.
  Fact 0.14: Robert Holles was a writer for the series.
  Fact 0.15: Richard Harris was a writer for the series.
Sentence 1: The Two of Us: My Life with John Thaw () is a 2004 biography written by British actress Sheila Hancock. It is a double biography that focuses on the lives of both Sheila Hancock and her husband John Thaw (also an actor), and tells the story of their lives and their 28-year marriage.
  Fact 1.0: The Two of Us: My Life with John Thaw is a 2004 biography written by British actress Sheila Hancock.
  Fact 1.1: The Two of Us is a double biography that focuses on the lives of Sheila Hancock and her husband John Thaw, who is also an actor.
  Fact 1.2: The Two of Us tells the story of Sheila Hancock's and John Thaw's lives and their 28-year marriage.

Retrieved items:
<item 1>
Colleen Ballinger
Ballinger then purchased a new home in Encino, California. Ballinger met actor Erik Stocklin in 2016 when she cast him to play Miranda's love interest in Haters
Back Off. The couple began dating by early 2018 and confirmed the relationship publicly in June 2018. Later the same month, Ballinger announced that she and
Stocklin are engaged and expecting their first child.
</item 1>

<item 2>
Ann Perkins
Ann Perkins Parks and Recreation character First appearance ``Pilot ''Last appearance`` Ann and Chris'' (regular) ``One Last Ride ''(guest appearance) Portrayed
by Rashida Jones Information Occupation Nurse Health Department Public Relations Director of Pawnee, Indiana Spouse (s) Chris Traeger Children Oliver Perkins -
Traeger Leslie Perkins - Traeger
</item 2>

<item 3>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 3>

<item 4>
Redcap (TV series)
It starred John Thaw as Sergeant John Mann, a member of the Special Investigation Branch of the Royal Military Police and ran for two series and 26 episodes
between 1964 and 1966. Other actors appearing in the series included Kenneth Colley, Keith Barron, Windsor Davies, David Battley and Allan Cuthbertson. The
series was created by Jack Bell and employed a variety of writers including Roger Marshall, Troy Kennedy-Martin, Jeremy Paul, Robert Holles and Richard Harris.
</item 4>

<item 5>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 5>

<item 6>
Ant-Man (film)
Additionally, John Slattery and Hayley Atwell reprise their roles as Howard Stark and Peggy Carter, respectively, from previous MCU media. Slattery stated that
his involvement in Ant - Man was ``not that much more ''than his participation in Iron Man 2, while Atwell described her appearance as being`` more of a
cameo''. Abby Ryder Fortson portrays Cassie, the daughter of Lang and Maggie; Gregg Turkington appears as Dale, the manager of a Baskin - Robbins store; and
Martin Donovan plays Mitchell Carson, a former member of S.H.I.E.L.D. who works for Hydra and looks to purchase the Yellowjacket technology. YouTuber Anna Akana
portrays a writer in Luis' story at the end of the film. Garrett Morris, who portrayed Ant - Man in a Saturday Night Live sketch, appears as a taxi driver. Ant
- Man co-creator Stan Lee makes a cameo appearance in the film as a bartender. Chris Evans and Sebastian Stan make uncredited appearances during the
post-credits scene as Steve Rogers / Captain America and Bucky Barnes / Winter Soldier, respectively.
</item 6>

<item 7>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 7>

<item 8>
List of The Blacklist characters
Brian Dennehy as Dominic Wilkinson, Katarina's father and Liz's birth grandfather who blamed Reddington. He tasked Dom in hiding a box containing a key for an
island off the coast of Brunei. Red explained he was trying to avoid coming back to Dom after the first time because of both the war with Kaplan and his need to
protect Dom. He tells Dom that if he does n't return alive and Kaplan kills him, Red asks Dom to find Liz and tell the truth about him being her grandfather. In
``The Invisible Hand '', after Liz questions him about his involvement as a Soviet spy, he calls Red to inform him that she is getting closer to the truth and
that he needs to tell her soon.
</item 8>

<item 9>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 9>

<item 10>
Callie Torres
Callie and Arizona have a five - year relationship, ultimately marrying in the seventh season and divorcing in the eleventh season. Callie starts a new
relationship with Penny Blake and leaves to go to New York with her in the twelfth - season finale. Shonda Rhimes spoke on Ramirez's abrupt departure, saying,
``This one was different because it was n't a big planned thing. I had a different plan going and when Sara came in and said, 'I really need to take this
break,' I was lucky that we'd shot the end of the season with her going to New York. ''
</item 10>
=== END ITEM id=88c26d80d433b838 ===
