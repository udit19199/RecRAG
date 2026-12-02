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

=== ITEM id=db878b55559efe87 ===
Gold sentences and facts:
Sentence 0: The Battle of Okinawa (Japanese: 沖縄戦 , Hepburn: Okinawa-sen ) (Okinawan: 沖縄戦 , "Uchinaa ikusa " ), codenamed Operation Iceberg, was a major battle of the Pacific War fought on the island of Okinawa by United States Marine and Army forces against the Imperial Japanese Army and included the largest amphibious assault in the Pacific War during World War II, the April 1, 1945, invasion of Okinawa itself.
  Fact 0.0: The Battle of Okinawa is also known as 沖縄戦 (Okinawa-sen in Hepburn romanization) and as 'Uchinaa ikusa' in Okinawan.
  Fact 0.1: The Battle of Okinawa was codenamed Operation Iceberg.
  Fact 0.2: The Battle of Okinawa was a major battle of the Pacific War.
  Fact 0.3: The Battle of Okinawa was fought on the island of Okinawa.
  Fact 0.4: The Battle of Okinawa was fought by United States Marine and Army forces against the Imperial Japanese Army.
  Fact 0.5: The Battle of Okinawa included the largest amphibious assault in the Pacific War during World War II.
  Fact 0.6: The largest amphibious assault in the Pacific War was the April 1, 1945 invasion of Okinawa itself.
Sentence 1: Operation Diadem, also referred to as the Fourth Battle of Monte Cassino or, in Canada, the Battle of the Liri Valley, was an offensive operation undertaken by the Allies of World War II (U.S. Fifth Army and British Eighth Army in May 1944, as part of the Italian Campaign of World War II.
  Fact 1.0: Operation Diadem was also referred to as the Fourth Battle of Monte Cassino.
  Fact 1.1: In Canada, Operation Diadem was called the Battle of the Liri Valley.
  Fact 1.2: Operation Diadem was an offensive operation undertaken by the Allies of World War II.
  Fact 1.3: The Allies in Operation Diadem included the U.S. Fifth Army.
  Fact 1.4: The Allies in Operation Diadem included the British Eighth Army.
  Fact 1.5: Operation Diadem took place in May 1944.
  Fact 1.6: Operation Diadem was part of the Italian Campaign of World War II.

Retrieved items:
<item 1>
Battle of Okinawa
The Battle of Okinawa (Japanese: 沖縄戦 , Hepburn: Okinawa-sen ) (Okinawan: 沖縄戦 , "Uchinaa ikusa " ), codenamed Operation Iceberg, was a major battle of the
Pacific War fought on the island of Okinawa by United States Marine and Army forces against the Imperial Japanese Army and included the largest amphibious
assault in the Pacific War during World War II, the April 1, 1945, invasion of Okinawa itself.

 The 82-day battle lasted from April 1 until June 22, 1945.

 After a long campaign of island hopping, the Allies were planning to use Okinawa, a large island only 340 mi away from mainland Japan, as a base for air
operations for the planned invasion of the Japanese home islands.
</item 1>

<item 2>
Operation Epsom
Operation Epsom, also known as the First Battle of the Odon, was a British Second World War offensive that took place between 26 and 30 June 1944, during the
Battle of Normandy.

 The offensive was intended to outflank and seize the German-occupied city of Caen, an important Allied objective, in the early stages of Operation Overlord,
the Allied invasion of north-west Europe.
</item 2>

<item 3>
Myron F. Diduryk
Myron F. Diduryk (July 15, 1938 to April 24, 1970) was a Ukrainian-American United States Army Major, who played a key role as an infantry company commander in
the Battle of Ia Drang, the first major battle of the Vietnam War.

 His exploits in that battle were described by Hal Moore in, "We Were Soldiers Once and Young".

 Moore said that Diduryk was, “… the finest battlefield company commander I had ever seen, bar none.”

 Diduryk was killed in action on his second tour in Vietnam.
</item 3>

<item 4>
Battle of Guam (1941)
The First Battle of Guam was an engagement during the Pacific War in World War II, and took place from 8 December to 10 December 1941 on Guam in the Mariana
Islands between Japan and the United States.

 The American garrison was defeated by Japanese forces on 10 December, which resulted in an occupation until the Second Battle of Guam in 1944.
</item 4>

<item 5>
Battle of Bataan
The Battle of Bataan (7 January – 9 April 1942) represented the most intense phase of Imperial Japan's invasion of the Philippines during World War II.

 In January 1942, forces of the Imperial Japanese Army and Navy invaded Luzon along with several islands in the Philippine Archipelago after the bombing of the
American naval base at Pearl Harbor.

 The commander-in-chief of all Filipino and American forces in the islands, General Douglas MacArthur, consolidated all of his Luzon-based units on the Bataan
Peninsula to fight against the Japanese invaders.

 By this time, the Japanese controlled nearly all of Southeast Asia.

 The Bataan peninsula and the island of Corregidor were the only remaining Allied strongholds in the region.

 Despite a lack of supplies, Filipino and American forces managed to fight the Japanese for three months, engaging them initially in a fighting retreat
southward.

 As the combined Filipino and American forces made a last stand, the delay cost the Japanese valuable time and prevented immediate victory across the Pacific.
</item 5>

<item 6>
Battle of Manila (1898)
The Battle of Manila, sometimes called the Mock Battle of Manila, was a land engagement which took place in Manila on August 13, 1898, at the end of the
Spanish–American War, four months after the decisive victory by Commodore Dewey's Asiatic Squadron at the Battle of Manila Bay.

 The belligerents were Spanish forces led by Governor-General of the Philippines Fermín Jáudenes, and American forces led by United States Army Brigadier
General Wesley Merritt and United States Navy Commodore George Dewey.

 American forces were supported by units of the Philippine Revolutionary Army, led by Emilio Aguinaldo.
</item 6>

<item 7>
HMS Diomede (D92)
HMS "Diomede" was a "Danae"-class cruiser of the Royal Navy.

 Constructed at Vickers Armstrong, Barrow, she was constructed too late to take part in World War I and was consequently completed at the Royal Dockyard,
Portsmouth.

 Between the wars, she served on the China Station, Pacific waters, East Indies Waters and from 1936 onwards, in reserve.

 In World War II she performed four years of arduous war duty, during which time she captured the German blockade runner "Idarwald" .

 Between 22 July 1942 and 24 September 1943 she was converted to a training ship at Rosyth Dockyard.

 In 1945 she was placed in reserve and scrapped a year later.
</item 7>

<item 8>
Duncan v. Kahanamoku
Duncan v. Kahanamoku, 327 U.S. 304 (1946), was a decision by the United States Supreme Court.

 It is often associated with the Japanese exclusion cases ("Hirabayashi v. United States", "Korematsu v. United States" and "Ex parte Endo") because it involved
wartime curtailment of fundamental civil liberties under the aegis of military authority, though in this case neither the plaintiff nor the nominal defendant
were Japanese.
</item 8>

<item 9>
Battle of Manila (1574)
The Battle of Manilla (1574) was a battle in the Manila area mainly in the location of what is now Parañaque between Chinese pirates, led by Limahong and the
Spanish colonial forces and their native allies.

 The battle occurred on November 29, 1574 when Limahong's fleet landed in the town of Parañaque and from there, began to assault the fortifications of
Intramuros.

 Initially, the inhabitants where disorganized and Limahong's forces routed them.

 Furthermore, the Chinese killed the Master-of-Camp of the Spanish, Martin De Goiti.

 This caused them to delay their assault on Manila as Martin de Goiti's house was an obstacle in their march.

 However, upon the arrival of a certain Filipino hero called, Galo, resistance started to organize.

 Under Galo's command, they were able to resist China-born Limahong until Mexico-born Juan de Salcedo arrived from Ilocos with 300 Ilocano Warriors and Limahong
was defeated and eventually forced to retreat.

 Thereafter Limahong abandoned his plans to invade Manila and instead, set up a temporary kingdom in Pangasinan.
</item 9>

<item 10>
Operation Diadem
Operation Diadem, also referred to as the Fourth Battle of Monte Cassino or, in Canada, the Battle of the Liri Valley, was an offensive operation undertaken by
the Allies of World War II (U.S. Fifth Army and British Eighth Army in May 1944, as part of the Italian Campaign of World War II.

 "Diadem" was supported by air attacks called Operation Strangle.

 The opposing force was the German 10th Army.
</item 10>

<item 11>
Battle of Saipan
The Battle of Saipan was a battle of the Pacific campaign of World War II, fought on the island of Saipan in the Mariana Islands from 15 June to 9 July 1944.

 The Allied invasion fleet embarking the expeditionary forces left Pearl Harbor on 5 June 1944, the day before Operation Overlord in Europe was launched.

 The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division, commanded by Lieutenant General Holland Smith, defeated the 43rd
Infantry Division of the Imperial Japanese Army, commanded by Lieutenant General Yoshitsugu Saito.
</item 11>

<item 12>
Allied invasion of Italy
The Allied invasion of Italy was the Allied amphibious landing on mainland Italy that took place on 3 September 1943 during the early stages of the Italian
Campaign of World War II.

 The operation was undertaken by General Sir Harold Alexander's 15th Army Group (comprising General Mark W. Clark and General Bernard Montgomery's British
Eighth Army) and followed the successful invasion of Sicily.

 The main invasion force landed around Salerno on 9 September on the western coast in Operation Avalanche, while two supporting operations took place in
Calabria (Operation Baytown) and Taranto (Operation Slapstick).
</item 12>

<item 13>
Battle of Guam (1944)
The Second Battle of Guam (21 July – 10 August 1944) was the American recapture of the Japanese-held island of Guam, a U.S. territory in the Mariana Islands
captured by the Japanese from the U.S. in the 1941 First Battle of Guam during the Pacific campaign of World War II.
</item 13>

<item 14>
Operation Kikusui
Operation Kikusui (菊水作戦 , Kikusui sakusen ) was a series of suicidal air attacks by Imperial Japanese forces during the Battle of Okinawa against Allied fleets
in the waters around Okinawa, as part of Operation Ten-Go.

 The name of the operation, "Kikusui", comes from the hata-jirushi of the samurai Kusunoki Masashige.
</item 14>

<item 15>
Battle of the Ch'ongch'on River
The Battle of the Ch'ongch'on River, also known as the Battle of the Ch'ongch'on () or the Second Phase Campaign Western Sector (), was a decisive battle in the
Korean War, and it took place from November 25 to December 2, 1950, along the Ch'ongch'on River Valley in the northwestern part of North Korea.

 In response to the successful Chinese First Phase Campaign against the United Nations forces, General Douglas MacArthur launched the Home-by-Christmas
Offensive to evict the Chinese forces from Korea and to end the war.

 Anticipating this reaction, the Chinese People's Volunteer Army Commander Peng Dehuai planned a counteroffensive, dubbed the "Second Phase Campaign", against
the advancing UN forces.
</item 15>

<item 16>
Operation Diadem order of battle
Operation Diadem order of battle is a listing of the significant formations that were involved in the fighting on the Winter Line and at the Anzio bridgehead
south of Rome during "Operation Diadem" in May - June 1944 which resulted in the Allied breakthrough at Cassino and the breakout at Anzio leading to the capture
of Rome.
</item 16>

<item 17>
Battle of Attu
The Battle of Attu, which took place from 11–30 May 1943, was a battle fought between forces of the United States, aided by Canadian reconnaissance and
fighter-bomber support, and the Empire of Japan on Attu Island off the coast of the Territory of Alaska as part of the Aleutian Islands Campaign during the
American Theater and the Pacific Theater and was the only land battle of World War II fought on incorporated territory of the United States.

 It is also the only land battle in which Japanese and American forces fought in Arctic conditions.
</item 17>

<item 18>
Battle of Manila (1945)
The Battle of Manila (February 3, 1945 – March 3, 1945) was a major battle of the Philippine campaign of 1944-45, during the Second World War.

 It was fought by American and Filipino forces against Japanese troops in Manila, the capital city of the Philippines.

 The month-long battle, which resulted in the death of over 100,000 civilians and the complete devastation of the city, was the scene of the worst urban
fighting in the Pacific theater.

 Japanese forces committed mass murder against Filipino civilians during the battle.

 Along with massive loss of life, the battle also destroyed architectural and cultural heritage dating back to the city's foundation.

 The battle ended the almost three years of Japanese military occupation in the Philippines (1942–1945).

 The city's capture was marked as General Douglas MacArthur's key to victory in the campaign of reconquest.
</item 18>

<item 19>
HMS Illustrious (87)
Her aircraft attacked several targets in the Japanese-occupied Dutch East Indies over the following year before "Illustrious" was transferred to the newly
formed British Pacific Fleet (BPF).

 The carrier participated in the early stages of the Battle of Okinawa until mechanical defects arising from accumulated battle damage became so severe that she
was ordered home early for repairs in May 1945.
</item 19>

<item 20>
George McMillin
George Johnson McMillin (November 25, 1889 – August 29, 1983 ) was a United States Navy Rear Admiral who served as the 38th and final Naval Governor of Guam.

 He graduated from the United States Naval Academy in 1911 and served as an officer during four separate conflicts: World War I, the occupation of the Dominican
Republic, the United States occupation of Veracruz, and World War II.

 He served on the staff of both the Naval Academy and the Naval War College as well.

 He is most remembered as the commander who surrendered Guamanian forces to a much larger Japanese force during the First Battle of Guam, only the second battle
of World War II involving the United States.

 He had previously evacuated all but one civilian American citizen from the island and attempted to rebuild defenses after a strong typhoon devastated the
island the year before.

 On December 8, 1941, Japanese forces invaded Guam and McMillin surrendered two days later.

 He spent the rest of the war at various Japanese prisoner of war camps.
</item 20>
=== END ITEM id=db878b55559efe87 ===

=== ITEM id=9a4bd01eb3cf106f ===
Gold sentences and facts:
Sentence 0: The 2018 Winter Olympics , officially known as the XXIII Olympic Winter Games ( French : Les XXIIIèmes Jeux olympiques d'hiver ; Hangul : 제 23 회 동계 올림픽 ; RR : Je - isipsamhoe Donggye Ollimpik ) and commonly known as PyeongChang 2018 ( ( phjʌŋ. tɕhaŋ ) ) , is a major international multi-sport event scheduled to take place from 9 to 25 February 2018 in Pyeongchang County , South Korea .
  Fact 0.0: The 2018 Winter Olympics are officially known as the XXIII Olympic Winter Games.
  Fact 0.1: The French name of the 2018 Winter Olympics is Les XXIIIemes Jeux olympiques d'hiver.
  Fact 0.2: The Hangul name of the 2018 Winter Olympics is 제 23 회 동계 올림픽.
  Fact 0.3: The Revised Romanization name of the 2018 Winter Olympics is Je - isipsamhoe Donggye Ollimpik.
  Fact 0.4: The 2018 Winter Olympics are commonly known as PyeongChang 2018.
  Fact 0.5: The 2018 Winter Olympics is a major international multi-sport event.
  Fact 0.6: The 2018 Winter Olympics is scheduled to take place from 9 to 25 February 2018.
  Fact 0.7: The 2018 Winter Olympics is scheduled to take place in Pyeongchang County, South Korea.
Sentence 1: XXIII Olympic Winter Games Host city Pyeongchang , South Korea Motto Passion . Connected . Korean : 하나 된 열정 . ( Hanadoen Yeoljeong ) Nations participating 90 ( estimated ) Events 102 in 7 sports ( 15 disciplines ) Opening ceremony 9 February ( 31 days from now ) Closing ceremony 25 February Stadium Pyeongchang Olympic Stadium Winter < Sochi 2014 Beijing 2022 > Summer < Rio de Janeiro 2016 Tokyo 2020 >
  Fact 1.0: The XXIII Olympic Winter Games have host city Pyeongchang, South Korea.
  Fact 1.1: The motto of the XXIII Olympic Winter Games is Passion. Connected.
  Fact 1.2: The Korean motto of the XXIII Olympic Winter Games is 하나 된 열정 (Hanadoen Yeoljeong).
  Fact 1.3: An estimated 90 nations are participating in the XXIII Olympic Winter Games.
  Fact 1.4: The XXIII Olympic Winter Games have 102 events in 7 sports with 15 disciplines.
  Fact 1.5: The opening ceremony of the XXIII Olympic Winter Games is on 9 February.
  Fact 1.6: The page states the opening ceremony of the XXIII Olympic Winter Games is 31 days from now.
  Fact 1.7: The closing ceremony of the XXIII Olympic Winter Games is on 25 February.
  Fact 1.8: The stadium of the XXIII Olympic Winter Games is Pyeongchang Olympic Stadium.
  Fact 1.9: The navigation box lists Sochi 2014 and Beijing 2022 as Winter Games.
  Fact 1.10: The navigation box lists Rio de Janeiro 2016 and Tokyo 2020 as Summer Games.

Retrieved items:
<item 1>
2018 Winter Olympics
Wikivoyage has a travel guide for Pyeongchang 2018 Winter Olympics . Pyeongchang 2018 Pyeongchang 2018 ( IOC ) Preceded by Sochi Winter Olympics Pyeongchang
XXIII Olympic Winter Games ( 2018 ) Succeeded by Beijing Olympic Games Ceremonies Charter Participating nations Summer Olympics Winter Olympics Host cities Bids
Venues IOC NOCs Country codes Medal Medal tables Medalists Ties Diploma Scandals and controversies Colonialism Doping Sports Symbols Torch relays Pierre de
Coubertin medal Women Deaths WWI Olympic video games Summer Games 1896 Athens 1900 Paris 1904 St.
</item 1>

<item 2>
2018 Winter Olympics
1 Official sanctions 10.3. 2 Reaction in Russia 10.3. 3 Criticism 11 See also 12 Notes and references 13 External links Bidding ( edit ) Main article : Bids for
the 2018 Winter Olympics Pyeongchang bid to host both the 2010 and 2014 Winter Olympic Games but lost in the final rounds of voting by three and four votes
respectively . Pyeongchang won its bid for the 2018 Winter Olympic Games in the first round of voting , receiving 63 of the 95 votes cast , giving it the
majority required to be elected host city . Munich also launched a bid to host these Games . Prior to Beijing 's successful 2022 Winter Olympics bid , Munich
would have become the first city to host both the Winter and the Summer Games , having previously hosted the 1972 Summer Olympics , but received 25 votes .
Annecy ( in southeastern France ) launched a bid , but failed to secure public support from local citizens . Their bid received seven votes .
</item 2>

<item 3>
2018 Winter Olympics
Poland Portugal Puerto Rico Romania San Marino Serbia Singapore Slovakia Slovenia South Africa South Korea ( host ) Spain Sweden Switzerland Chinese Taipei
Thailand Timor - Leste Togo Turkey Ukraine United States Uzbekistan Calendar ( edit ) All dates are KST ( UTC + 9 ) OC Opening ceremony Event competitions Event
finals EG Exhibition gala CC Closing ceremony February 8th Thu 9th Fri 10th Sat 11th Sun 12th Mon 13th Tue 14th Wed 15th Thu 16th Fri 17th Sat 18th Sun 19th Mon
20th Tue 21st Wed 22nd Thu 23rd Fri 24th Sat 25th Sun Events Ceremonies OC CC N / A Alpine skiing 11 Biathlon 11 Bobsleigh Cross country skiing 12 Curling
Figure skating EG 5 Freestyle skiing 10 Ice hockey Luge Nordic combined Short track speed skating 8 Skeleton Ski jumping Snowboarding 10 Speed skating 14 Total
events 5 7 8 8 6 7 5 9 6 5 7 8 6 8 102 Cumulative total 5 12 20 28 34 41 46 55
</item 3>

<item 4>
2018 Winter Olympics
North Korean athletes will be allowed to cross the DMZ into South Korea since two North Korean figure skaters qualified . North Korea agreed in negotiations
with South Korea to send the qualified athletes for the Winter Olympics . Russia 's status remained unclear due to the state - sponsored doping scandal . On 5
December 2017 it was announced that the Russian Olympic Committee was suspended effective immediately . Individual athletes who qualified and can demonstrate
they have complied with the IOC 's doping regulations will be allowed to compete as `` Olympic Athletes from Russia , '' ( OAR ) under a neutral flag and with
the Olympic anthem played in any ceremony . ( hide ) Participating National Olympic Committees Albania Andorra Argentina Armenia Australia Austria Azerbaijan
Belarus Belgium Bermuda Bolivia Bosnia and Herzegovina Brazil Bulgaria Canada Chile China Colombia Croatia Cyprus Czech Republic Denmark Dominica Ecuador
Eritrea Estonia Finland France Georgia Germany Great Britain Greece Hong Kong Hungary Iceland India Iran Ireland Israel Italy Japan Kazakhstan Kenya Kosovo
Kyrgyzstan Latvia Lebanon Liechtenstein Lithuania Luxembourg Macedonia Madagascar Malaysia Malta Mexico Moldova Monaco Mongolia Montenegro Morocco Netherlands
New Zealand North Korea Norway Olympic Athletes from Russia Pakistan Peru Philippines Poland Portugal Puerto Rico Romania San Marino Serbia Singapore Slovakia
Slovenia South Africa South Korea ( host ) Spain Sweden
</item 4>

<item 5>
2018 Winter Olympics
Louis 1908 London 1912 Stockholm 1916 Berlin 1920 Antwerp 1924 Paris 1928 Amsterdam 1932 Los Angeles 1936 Berlin 1940 Tokyo 1944 London 1948 London 1952
Helsinki 1956 Melbourne 1960 Rome 1964 Tokyo 1968 Mexico City 1972 Munich 1976 Montreal 1980 Moscow 1984 Los Angeles 1988 Seoul 1992 Barcelona 1996 Atlanta 2000
Sydney 2004 Athens 2008 Beijing 2012 London 2016 Rio de Janeiro 2020 Tokyo 2024 Paris 2028 Los Angeles 2032 TBD Winter Games 1924 Chamonix 1928 St. Moritz 1932
Lake Placid 1936 Garmisch - Partenkirchen 1940 Sapporo 1944 Cortina d'Ampezzo 1948 St.
</item 5>

<item 6>
2018 Winter Olympics
Korean : 하나 된 열정 . ( Hanadoen Yeoljeong ) Nations participating 90 ( estimated ) Events 102 in 7 sports ( 15 disciplines ) Opening ceremony 9 February ( 31 days
from now ) Closing ceremony 25 February Stadium Pyeongchang Olympic Stadium Winter < Sochi 2014 Beijing 2022 > Summer < Rio de Janeiro 2016 Tokyo 2020 >
Pyeongchang Location in South Korea Pyeongchang Winter Olympics Hangul 평창 동계 올림픽 Hanja 平 昌 冬季 올림픽 Revised Romanization Pyeongchang Donggye Ollimpik McCune --
Reischauer P'yŏngch'ang Tonggye Ollimp'ik Part of a series on 2018 Winter Olympics ( show ) Bid process ( bid details ) Venues Torch relay Mascots Broadcasters
Opening ceremony ( flag bearers ) Chronological summary Medal table ( medalists ) World and Olympic records Concerns and controversies Closing ceremony ( flag
bearers ) Paralympics IOC KOC POCOG The 2018 Winter Olympics ,
</item 6>

<item 7>
2018 Winter Olympics
Pyeongchang Olympic Stadium -- opening and closing ceremonies Alpensia Ski Jumping Centre -- ski jumping , Nordic combined , snowboarding ( big air ) Alpensia
Biathlon Centre -- biathlon Alpensia Cross-Country Centre -- cross-country skiing , Nordic combined Alpensia Sliding Centre -- luge , bobsleigh , and skeleton
Olympic Village Yongpyong Alpine Centre -- alpine skiing ( slalom , giant slalom ) Stand - alone venues ( edit ) Bokwang Snow Park -- freestyle skiing and
snowboard Jeongseon Alpine Centre -- alpine skiing ( downhill , super-G , and combined ) Gangneung ( coastal cluster ) ( edit ) The coastal cluster is located
in the city of Gangneung .
</item 7>

<item 8>
2018 Winter Olympics
Pyeongchang will be the third Asian city to host the Winter Games ; the first two were in Japan , at Sapporo ( 1972 ) and Nagano ( 1998 ) . Contents ( hide ) 1
Bidding 1.1 Host city election 2 Tickets 3 Preparations 3.1 Torch relay 4 Venues 4.1 Pyeongchang ( Mountain cluster ) 4.1. 1 Alpensia Sports Park 4.1. 2 Stand -
alone venues 4.2 Gangneung ( Coastal cluster ) 5 Sports 6 Participating National Olympic Committees 7 Calendar 8 Marketing 8.1 Branding 8.2 Mascots 9
Broadcasting rights 10 Concerns and controversies 10.1 Security 10.2 Jeongseon Alpine Centre Ecological Issues 10.3 Russian doping 10.3. 1 Official sanctions
10.3. 2 Reaction in Russia 10.3.
</item 8>

<item 9>
2018 Winter Olympics
The first tasks of the organizing committee were putting together a master plan for the games as well as forming a design for the venues . The IOC Coordination
Commission for the 2018 Winter Olympics made their first visit to Pyeongchang in March 2012 . By then , construction was already underway on the Olympic Village
. In June 2012 , construction began on a high - speed rail line that will connect Pyeongchang to Seoul . Olympic venues 2018 The International Paralympic
Committee met for an orientation with the Pyeongchang 2018 organizing committee in July 2012 . Then - IOC President Jacques Rogge visited Pyeongchang for the
first time in February 2013 . On 27 June 2014 the Pyeongchang Olympic Committee announced their mascot selection contest . The contest ran from 15 September
2014 to 30 September 2014 . The 2013 Special Olympics World Winter Games were held in Pyeongchang .
</item 9>

<item 10>
2018 Winter Olympics
The New York Times . Retrieved 9 January 2018 . Jump up ^ `` With one year until 2018 Winter Games , Russia 's status murky '' . 9 February 2017 . Jump up ^ ``
IOC suspends Russian NOC and creates a path for clean individual athletes to compete in Pyeongchang 2018 under the Olympic flag '' . IOC. 5 December 2017 .
Retrieved 5 December 2017 . Jump up ^ `` Quota allocation for Alpine skiing '' . www.data.fis-ski.com/ . International Ski Federation ( FIS ) . 8 August 2017 .
Retrieved 8 August 2017 . Jump up ^ `` 2018 Winter Olympics '' . IIHF . iihf.com . Retrieved 18 May 2015 . Jump up ^ `` Quota allocation for Cross-country
skiing '' . www.data.fis-ski.com/ . International Ski Federation ( FIS ) . 8 August 2017 . Retrieved 8 August 2017 . Jump up ^ `` Pyeongchang 2018 Winter
Olympics '' .
</item 10>

<item 11>
2018 Winter Olympics
Archived from the original ( PDF ) on 18 March 2012 . Retrieved 8 August 2012 . ^ Jump up to : `` Pyeongchang 2018 move venue for Opening and Closing Ceremonies
Winter Olympics 2018 '' . insidethegames.biz. 6 July 2012 . Retrieved 8 August 2012 . Jump up ^ `` Winter Olympics : Big air , mixed curling among new 2018
events '' . BBC Sport . BBC . Retrieved 21 June 2017 . Jump up ^ `` NHL will not participate in 2018 Pyeongchang Olympic Games '' . Sportsnet. Rogers Media .
Retrieved 3 April 2017 . Jump up ^ `` Olympics and N.H.L. Face Off Over Who Pays to Insure Players '' . The New York Times . The New York Times Company . 19 May
2016 . Retrieved 21 May 2016 . Jump up ^ `` IOC decides not to cover costs for NHL players at Olympics '' . Sportsnet. Rogers Media . 23 April 2016 .
</item 11>

<item 12>
2018 Winter Olympics
The 2013 Special Olympics World Winter Games were held in Pyeongchang . The Pyeongchang Organizing Committee for the 2018 Olympic & Paralympic Winter Games
created Pyeongchang WINNERS in 2014 by recruiting university students living in South Korea to spread awareness of the Olympic Games through social networking
services and news articles . Torch relay ( edit ) Main article : 2018 Winter Olympics torch relay Venues ( edit ) Main article : Venues of the 2018 Winter
Olympics and Paralympics Dragon Valley Ski Resort Pyeongchang ( mountain cluster ) ( edit ) Alpensia sports park ( edit ) The Alpensia Resort in Daegwallyeong -
myeon will be the focus of the 2018 Pyeongchang Winter Olympics .
</item 12>

<item 13>
2018 Winter Olympics
officially known as the XXIII Olympic Winter Games ( French : Les XXIIIèmes Jeux olympiques d'hiver ; Hangul : 제 23 회 동계 올림픽 ; RR : Je - isipsamhoe Donggye
Ollimpik ) and commonly known as PyeongChang 2018 ( ( phjʌŋ. tɕhaŋ ) ) , is a major international multi-sport event scheduled to take place from 9 to 25
February 2018 in Pyeongchang County , South Korea . The elected host city was announced on 6 July 2011 by the International Olympic Committee ( IOC ) after the
123rd IOC Session in Durban , South Africa . Pyeongchang won its bid on the first round of voting , receiving more votes than both Munich , Germany and Annecy ,
France combined . These will be South Korea 's second Olympic Games and its first Winter Games ; Seoul hosted the Summer Games in 1988 .
</item 13>

<item 14>
2018 Winter Olympics
The Gangneung Olympic Park will include the following four venues : Gangneung Hockey Centre -- ice hockey ( men competition ) Gangneung Curling Centre --
curling Gangneung Oval -- speed skating Gangneung Ice Arena -- short track speed skating and figure skating In addition , a stand - alone venue is located on
the grounds of Catholic Kwandong University : Kwandong Hockey Centre -- ice hockey ( women competition ) Sports ( edit ) The 2018 Winter Olympics will feature
102 events in 15 sports . Four new disciplines in existing sports will be introduced in Pyeongchang , including big air snowboarding , mixed doubles curling ,
mass start speed skating , and mixed team alpine skiing . For the first time since 1998 , the National Hockey League will not provide accommodations ( including
a break in the season for all teams during the Olympics ) to allow its players to participate in the men 's ice hockey tournament . The NHL 's decision stemmed
from their demands that the IOC cover the cost of insuring the NHL players who participate in the Games .
</item 14>

<item 15>
2018 Winter Olympics
Mexico Peru Puerto Rico United States Asia China Hong Kong India Iran Japan Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia North Korea Pakistan Philippines
Singapore South Korea Chinese Taipei Thailand Timor - Leste Uzbekistan Europe Albania Andorra Armenia Austria Azerbaijan Belarus Belgium Bosnia and Herzegovina
Bulgaria Croatia Cyprus Czech Republic Denmark Estonia Finland France Georgia Germany Great Britain Greece Hungary Iceland Ireland Israel Italy Kosovo Latvia
Liechtenstein Lithuania Luxembourg Macedonia Malta Moldova Monaco Montenegro Netherlands Norway Poland Portugal Romania San Marino Serbia Slovakia Slovenia
Spain Sweden Switzerland Turkey Ukraine Oceania Australia New Zealand Other Olympic Athletes from Russia Venues of the 2018 Winter Olympics Pyeongchang Mountain
Cluster Alpensia Biathlon Centre Cross-Country Centre Ski Jumping Centre Convention Centre IBC Alpensia Sliding Centre Yongpyong Alpine Centre Pyeongchang
Olympic Stadium Pyeongchang Olympic Village Bokwang Phoenix Park Stand - alone venues : Jeongseon Alpine Centre Phoenix Snow Park Gangneung Coastal Cluster
Gangneung Olympic Park Gangneung Curling Centre Gangneung Hockey Centre Gangneung Ice Arena Gangneung Oval Kwandong Hockey Centre Gangneung Olympic Village
Italics indicate non-competition venues .
</item 15>

<item 16>
2018 Winter Olympics
Numbers in parentheses indicate the number of medal events contested in each sports discipline . Alpine skiing ( 11 ) ( details ) Biathlon ( 11 ) ( details )
Bobsleigh ( 3 ) ( details ) Cross-country skiing ( 12 ) ( details ) Curling ( 3 ) ( details ) Figure skating ( 5 ) ( details ) Freestyle skiing ( 10 ) ( details
) Ice hockey ( 2 ) ( details ) Luge ( 4 ) ( details ) Nordic combined ( 3 ) ( details ) Short track speed skating ( 8 ) ( details ) Skeleton ( 2 ) ( details )
Ski jumping ( 4 ) ( details ) Snowboarding ( 10 ) ( details ) Speed skating ( 14 ) ( details ) Participating national Olympic committees ( edit ) A total of 90
teams have qualified at least one athlete so far ( 89 nations , and the delegation from Russia which will compete under the IOC flag ) . Ecuador , Eritrea ,
Kosovo , Malaysia , and Singapore are scheduled to make their Winter Olympics debut if they decide to participate .
</item 16>

<item 17>
2018 Winter Olympics
The name of the host city has been intentionally formatted in all official materials as `` PyeongChang '' , rather than `` Pyeongchang '' . This is to alleviate
potential confusion with Pyongyang , the similarly - named capital of neighbouring North Korea . The official pictograms for 24 sports across 15 disciplines
were revealed in January 2017 and are designed using the Korean alphabet as inspiration . Mascots ( edit ) Main article : Soohorang and Bandabi The official
mascots for the Games , Soohorang ( 수 호랑 ) , a white tiger , and Bandabi ( 반 다비 ) , an Asiatic black bear , were unveiled on 2 June 2016 . Broadcasting rights (
edit ) Main article : List of 2018 Winter Olympics broadcasters Broadcast rights to the 2018 Winter Olympics in some countries were already sold as part of long
- term broadcast rights deals , including the Games ' local rightsholder SBS -- which extended its rights to the Olympics in July 2011 through 2024 .
</item 17>

<item 18>
2018 Winter Olympics
In the United States , the Games will once again be broadcast by NBC under a long - term contract with NBCUniversal ; it will be NBC 's first Olympics without
long - time primary host Bob Costas , who announced on 7 February 2017 his retirement from the role in favour of Mike Tirico . On 28 March 2017 , NBC also
announced that it would air most primetime coverage simultaneously in all time zones in the United States , rather than tape - delayed for the West Coast .
Concerns and controversies ( edit ) Main article : Concerns and controversies at the 2018 Winter Olympics Security ( edit ) On 20 September 2017 , South Korea
's President Moon Jae - in said the country is pushing to ensure security at the Pyeongchang Winter Olympic Games amid rising tensions over North Korea 's
nuclear tests and a series of missile launches . However , on the next day , French Minister of Youth Affairs and Sports Laura Flessel - Colovic said France 's
Winter Olympics team will boycott the games unless South Korea 's security is guaranteed . On 22 September 2017 , Austria and Germany joined France in
considering not attending the Games .
</item 18>

<item 19>
2018 Winter Olympics
Moritz 1952 Oslo 1956 Cortina d'Ampezzo 1960 Squaw Valley 1964 Innsbruck 1968 Grenoble 1972 Sapporo 1976 Innsbruck 1980 Lake Placid 1984 Sarajevo 1988 Calgary
1992 Albertville 1994 Lillehammer 1998 Nagano 2002 Salt Lake City 2006 Turin 2010 Vancouver 2014 Sochi 2018 Pyeongchang 2022 Beijing 2026 TBD 2030 TBD Ancient
Olympic Games Intercalated Games 1906 Paralympic Games Youth Olympic Games Events at the 2018 Winter Olympics ( PyeongChang , South Korea ) Alpine skiing
Biathlon Bobsleigh Cross-country skiing Curling Figure skating Freestyle skiing Ice hockey men women Luge Nordic combined Short track speed skating Skeleton Ski
jumping Snowboarding Speed skating Nations at the 2018 Winter Olympics in Pyeongchang , South Korea Africa Eritrea Kenya Madagascar Morocco South Africa Togo
Americas Argentina Bermuda Bolivia Brazil Canada Chile Colombia Dominica Ecuador Mexico Peru Puerto Rico United States Asia China Hong Kong India Iran Japan
Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia
</item 19>

<item 20>
2018 Winter Olympics
Their bid received seven votes . Host city election ( edit ) Pyeongchang was elected as the host city at the 123rd IOC Session in Durban , earning the necessary
majority of at least 48 votes in just one round of voting . 2018 Winter Olympics bidding results City Nation Votes Pyeongchang South Korea 63 Munich Germany 25
Annecy France 7 Tickets ( edit ) Ticket prices for the 2018 Winter Olympics were announced in April 2016 and went on sale in October 2016 , ranging from ₩
20,000 ( approximately US $ 17 ) to ₩ 900,000 ( US $776 ) . Tickets for the opening and closing ceremonies range from ₩ 220,000 ( US $190 ) to ₩ 1.5 million (
US $1293 ) . The exact prices were determined through market research ; around 50 % of the tickets are expected to cost about ₩ 80,000 ( US $69 ) or less , and
tickets in sports that are relatively unknown in the region , such as biathlon and luge , will be made cheaper in order to encourage attendance .
</item 20>
=== END ITEM id=9a4bd01eb3cf106f ===

=== ITEM id=48563b22d84e3bf7 ===
Gold sentences and facts:
Sentence 0: Talking Heads were an American rock band formed in 1975 in New York City and active until 1991.
  Fact 0.0: Talking Heads were an American rock band.
  Fact 0.1: Talking Heads were formed in 1975.
  Fact 0.2: Talking Heads were formed in New York City.
  Fact 0.3: Talking Heads were active until 1991.
Sentence 1:  is a surf rock group that formed in Auburn, Alabama, in the early 1990s and came to prominence over the following decade.
  Fact 1.0: The group is a surf rock group.
  Fact 1.1: The group formed in Auburn, Alabama.
  Fact 1.2: The group formed in the early 1990s.
  Fact 1.3: The group came to prominence over the following decade.

Retrieved items:
<item 1>
1997 Tennessee Volunteers football team
The 1997 Tennessee Volunteers football team represented the University of Tennessee during the 1997 NCAA Division I-A football season.

 Quarterback Peyton Manning had already completed his degree in three years, and had been projected to be the top overall pick in the 1997 NFL Draft, but
returned to Tennessee for his senior year.

 The Volunteers opened the season with victories against Texas Tech and UCLA, but for the third time in his career, Manning fell to Florida, 33–20.

 The Vols won the rest of their regular season games, finishing 10–1, and advanced to the SEC Championship Game against Auburn.

 Down 20–7, Manning led the Vols to a 30–29 victory.

 Throwing for four touchdowns, he was named the game's MVP, but injured himself in the process.

 The #3 Vols were matched up with #2 Nebraska in the Orange Bowl.

 Had Tennessee won and top-ranked Michigan lost to Washington State in the Rose Bowl, the Vols would have been expected to win the national championship.
</item 1>

<item 2>
Motion City Soundtrack
Motion City Soundtrack was an American rock band that formed in Minneapolis, Minnesota in 1997.

 The band's line-up consisted of vocalist and guitarist Justin Pierre, lead guitarist Joshua Cain, keyboardist Jesse Johnson, bassist Matthew Taylor, and
drummer Tony Thaxton.

 Over the course of their nearly twenty-year career, the group toured heavily and released six studio albums, the majority on independent label Epitaph Records.

 The band's sound, at times described as pop punk or emo, made notable use of the Moog synthesizer.
</item 2>

<item 3>
Road to Nowhere
"Road to Nowhere" is a rock song written by David Byrne for the 1985 Talking Heads album "Little Creatures."

 It also appeared on "Best of Talking Heads", "", the "Once in a Lifetime" box set and the "Brick" box set.

 The song was released as a single in 1985 and reached number 25 on the Billboard Mainstream Rock Tracks and number 6 in the British, German and South African
singles charts.

 It also made number 8 on the Dutch Top 40.
</item 3>

<item 4>
The V.I.P.s (band)
The V.I.P.s were a British R&B musical ensemble formed in Carlisle, Cumberland, (North West England) in late 1963, out of an earlier outfit known as The
Ramrods, who had formed in Carlisle in 1960.

 After a change of personnel in April 1967, the band changed their name to "Art", and released the album "Supernatural Fairy Tales".

 They also participated to a psychedelic bizarre album called "Featuring The Human Host And The Heavy Metal Kids" by a collective known as Hapshash and the
Coloured Coat, formed by Guy Stevens and an influential British graphic design and avant-garde musical partnership between Michael English and Nigel Waymouth.

 The musicians involved in that project were Mike Harrison on keys and vocals, Luther Grosvenor on guitars, Greg Ridley on bass and Mike Kellie on drums, as
well as performances by Stevens, English and Waymouth.

 It was the first time that the term "heavy metal" was ever used in music, even though that album had nothing to do with heavy metal music, being closer to
psychedelic music.
</item 4>

<item 5>
The Best of Talking Heads
The Best of Talking Heads is a 2004 greatest hits album by Talking Heads, released by Sire/Rhino/Warner Bros., and contains in all 18 tracks, from the beginning
to the end of Talking Heads' history.

 It was released the same day (August 17, 2004) as the expanded reissue of "The Name of This Band Is Talking Heads".

 The album charted at number 87 on the ARIA Charts and charted at number 96 on the Ultratop Charts in Belgium.
</item 5>

<item 6>
Myron (duo)
Myron is a Swiss pop-rock duo based singing in English language and made up of lead singer Emanuel "Manu" Gut (also widely known by his stage name Manu-L) and
songwriter, guitarist and bass player Chris Haffner.

 The two met while working as studio musicians and they formed the band in 2003, in Basel, Switzerland.

 The band signed with Columbia Records of Sony BMG in 2007, and has released four albums and a number of singles that charted in Switzerland, with the single
"One Step Closer" being their biggest hit.

 The duo's sound is primarily soft contemporary rock with a definite melodic twist, and soul and pop/country influences.

 The duo that performs its concerts with a full live band including drummer, guitarist and keyboardist is signed to the Columbia Records label, part of Sony
Music Entertainment.
</item 6>

<item 7>
More Songs About Buildings and Food
More Songs About Buildings and Food is the second studio album by the American rock band Talking Heads, released in July 1978.

 The album was the first of three Talking Heads LPs produced by collaborator Brian Eno.

 It saw the group move musically toward a danceable style, crossing singer David Byrne's unusual delivery with new emphasis on the rhythm section (made up of
bassist Tina Weymouth and drummer Chris Frantz).
</item 7>

<item 8>
Manimal Vinyl
Manimal Vinyl is a Calabasas based record label founded in 2006 by experimental musician and fashion stylist, Paul Beahan.

 They were originally known as a psychedelic folk label that makes semi-annual tribute records for worldwide charities, having eventually switched to dance
music and progressive underground.

 They are the label who has release debut records from act ranging from Warpaint to Bat for Lashes and exclusive singles from Moby, Duran Duran, Carla Bruni,
Edward Sharpe and the Magnetic Zeros.

 In 2008, they founded the annual Manimal Festival in Pioneertown, California which ran from 2008-2010.

 The festival has featured line-ups with Edward Sharpe and the Magnetic Zeros, Warpaint, Ariel Pink and papercranes.

 Manimal has offices in Los Angeles and New York City.
</item 8>

<item 9>
Afrodiziak
In 1984 and 1985 they performed on Madness's albums "Keep Moving" and "Mad Not Mad" respectively, also appearing in the video for the Madness single "Sweetest
Girl".

 Also in 1985, they performed backing vocals on the first two songs on Howard Jones' second album, "Dream Into Action", both of which ("Things Can Only Get
Better" and "Life in One Day") became worldwide hit singles; later that year, they went on tour as part of Jones' band.

 Other acts the group sang backup for include Japan, Ian Gillan, Aztec Camera, Maxi Priest, Aswad, Sam Brown, and Julia Fordham.

 Besides "The Tube", Afrodiziak also appeared on "Top of the Pops", "The Old Grey Whistle Test", "Solid Gold", and "American Bandstand".

 They performed live at the Montreux Jazz Festival, Live Aid Japan, Red Nose Day of Charity, and the first Free Nelson Mandela Concert.
</item 9>

<item 10>
Talking Heads
Talking Heads were an American rock band formed in 1975 in New York City and active until 1991.

 The band comprised David Byrne (lead vocals, guitar), Chris Frantz (drums), Tina Weymouth (bass), and Jerry Harrison (keyboards, guitar).

 Described by critic Stephen Thomas Erlewine as "one of the most critically acclaimed bands of the '80s," the group helped to pioneer new wave music by
integrating elements of punk, art rock, funk, and world music with avant-garde sensibilities and an anxious, clean-cut image.
</item 10>

<item 11>
Auburn University
Auburn University (AU or Auburn) is a public research university in Auburn, Alabama, United States.

 With more than 22,000 undergraduate students and a total enrollment of more than 28,000 with 1,260 faculty members, Auburn is the second largest university in
Alabama.

 Auburn University is one of the state's two public flagship universities.
</item 11>

<item 12>
Man or Astro-man?
Man or Astro-man?

 is a surf rock group that formed in Auburn, Alabama, in the early 1990s and came to prominence over the following decade.
</item 12>

<item 13>
The Happenings
The Happenings are a pop music group that originated in the 1960s.

 Members of the original group, created in the spring of 1961 and initially called "The Four Grads" because all had just graduated from high school in Paterson,
New Jersey, were Bob Miranda, David Libert, Tom Giuliano, and Ralph DiVito.

 In 1968 DiVito was replaced by Bernie LaPorta and Lenny Conforti also joined to play drums in the touring band.

 Both LaPorta and Conforti took a hiatus from the northern New Jersey band, The Emerald Experience, to play and tour with The Happenings.

 That lineup performed mostly at colleges and universities until 1970, when Libert left the band to manage other groups, including George Clinton and
Parliament-Funkadelic, Living Colour, Brian Auger, Vanilla Fudge, The Runaways (Cherie Currie, Joan Jett, Lita Ford), Mother's Finest, Alice Cooper and Evelyn
"Champagne" King.
</item 13>

<item 14>
Talking Heads: 77
Talking Heads: 77 is the debut album by the American rock band Talking Heads, released in September 1977.

 The single "Psycho Killer" reached No. 92 on the Billboard Hot 100 Chart.

 In 2003, the album was ranked No. 290 on "Rolling Stone" magazine's The 500 Greatest Albums of All Time list.
</item 14>

<item 15>
Talking Heads Africa
Talking Heads (Africa) was introduced in Cape Town in 2008 as part of the Infecting the City public art festival.

 Talking Heads has four core components that form the project.

 These include: developing a platform for conversation and exchange with and between experts; creating a network of African thought leaders; shooting
mini-documentaries that define these leaders and their contributions; developing the tools to make this model work in cities all over the African continent.
</item 15>

<item 16>
The Agents (English band)
The Agents were a post-punk band formed in 1980 in Bristol, England.

 The band formed from the remnants of several bands that were playing the American Military bases circuit in Europe in the 1970s.

 The band were based in Mannheim, Germany and the lineup consisted of vocalist Swig (real name Richard Snow), guitarist Dave Libby, bassist Larry Burr and
drummer Nick Bahra.

 The band were known for an exciting live act and built up a big following in Europe.

 In 1981 they released "Everybody's Gonna Be Happy", a single printed in green vinyl with a gatefold sleeve.

 The album (of the same name), release the same year on Teldec, produced by Ingo Schantz.
</item 16>

<item 17>
Berlin (band)
Berlin is an American new wave band.

 The group was formed in Orange County in 1979 by John Crawford (bass guitar).

 Band members included Crawford, Terri Nunn (vocals), David Diamond (keyboards), Ric Olsen (guitar), Matt Reid (keyboards) and Rod Learned (drums).

 The band gained mainstream-commercial success in the early 1980s with singles including "The Metro", "Sex (I'm A..

.)

", "No More Words" and then in the mid 1980s with the chart-topping single "Take My Breath Away" from the 1986 film "Top Gun".
</item 17>

<item 18>
New World Man
"New World Man" is a track from the 1982 album "Signals" by Canadian rock band Rush.

 The song was the last and quickest composed song on the album, stemming from a suggestion by then-Rush producer Terry Brown to even out the lengths of the two
sides of the cassette version.

 It went to #1 (on the "RPM" national singles chart) in Canada, where it remained for two weeks in October 1982.

 Less successful in the United States, it nonetheless remains Rush's only American Top 40 hit, peaking at #21 on the "Billboard" singles chart for three weeks
in October and November 1982.

 It also topped the "Billboard" Top Tracks chart for two weeks (their first single to do so).

 "New World Man" also reached #42 in the UK; a remixed version released as a double A-side with "Countdown" later reached #36 in the UK in early 1983.
</item 18>

<item 19>
No Talking, Just Head
No Talking, Just Head is an album released in 1996 by The Heads, a band composed of Jerry Harrison, Tina Weymouth, and Chris Frantz of Talking Heads, joined by
a variety of guest singers.

 Its name may be seen as an allusion to the fact that Talking Heads' former vocalist, David Byrne, is the only member not involved.
</item 19>

<item 20>
Manimal Vinyl
Manimal has offices in Los Angeles and New York City.

 In 2015, Manimal signed on with legendary avant-garde artist Yoko Ono to release the highly anticipated sequel to 2007's "Yes, I'm A Witch" with "Yes, I'm A
Witch Too" which features collaborations and remixes from Death Cab for Cutie, Miike Snow, Penguin Prison, Moby, Peter Bjorn and John, Cibo Matto, and Sparks.
</item 20>
=== END ITEM id=48563b22d84e3bf7 ===

=== ITEM id=0e04b1367b28c65f ===
Gold sentences and facts:
Sentence 0:  It was released as the lead single from their fourth studio album, "Elephant", in March 2003, and reached number one on the Modern Rock Tracks—maintaining that position for three weeks.
  Fact 0.0: The song was released as the lead single from the fourth studio album of its act, "Elephant."
  Fact 0.1: The song was released in March 2003.
  Fact 0.2: The song reached number one on the Modern Rock Tracks.
  Fact 0.3: The song maintained its number one position on the Modern Rock Tracks for three weeks.
Sentence 1:  Released on April 1, 2003 on V2 Records, its release garnered near unanimous critical acclaim and commercial success, garnering a nomination for Album of the Year and a win for Best Alternative Music Album at the 46th Grammy Awards in 2004, peaking at No. 6 in the US "Billboard" charts and topping the UK album charts.
  Fact 1.0: The album "Elephant" was released on April 1, 2003.
  Fact 1.1: The album "Elephant" was released on V2 Records.
  Fact 1.2: The album "Elephant" garnered near unanimous critical acclaim.
  Fact 1.3: The album "Elephant" garnered commercial success.
  Fact 1.4: The album "Elephant" received a nomination for Album of the Year at the 46th Grammy Awards in 2004.
  Fact 1.5: The album "Elephant" won Best Alternative Music Album at the 46th Grammy Awards in 2004.
  Fact 1.6: The album "Elephant" peaked at No. 6 on the US "Billboard" charts.
  Fact 1.7: The album "Elephant" topped the UK album charts.

Retrieved items:
<item 1>
Grammy Award for Best Male Rap Solo Performance
The Grammy Award for Best Male Rap Solo Performance was an honor presented to male recording artists at the 45th Grammy Awards in 2003 and the 46th Grammy
Awards in 2004 for quality rap solo performances.

 The Grammy Awards, an annual ceremony that was established in 1958, and originally called the Gramophone Awards, are presented by the National Academy of
Recording Arts and Sciences of the United States to "honor artistic achievement, technical proficiency and overall excellence in the recording industry, without
regard to album sales or chart position".
</item 1>

<item 2>
Elephant (album)
Elephant is the fourth album by the American alternative rock duo The White Stripes.

 Released on April 1, 2003 on V2 Records, its release garnered near unanimous critical acclaim and commercial success, garnering a nomination for Album of the
Year and a win for Best Alternative Music Album at the 46th Grammy Awards in 2004, peaking at No. 6 in the US "Billboard" charts and topping the UK album
charts.
</item 2>

<item 3>
Premio Lo Nuestro 2003
Premio Lo Nuestro 2003 was the 15th anniversary of the awards.

 the show was hosted by Mexican presenters Marco Antonio Regil and Adal Ramones.

 Juanes, Thalía, Marc Anthony, Pilar Montenegro, Sin Bandera, Banda el Recodo and other Latin music greats gave electrifying performances.

 In the show, there was 36 awards winners with 135 nominations.

 In Pop genre, Awards was given for : Album of the Year, Best Male Artist, Best Female Artist, Best Group or duo, Best New Artist and Song of the Year.

 In Rock Genre : Best Rock Album and Best rock Performer of the Year.

 In Tropical genre : Best Tropical Album of the Year, Best Tropical Male Artist, Best Tropical Female Artist, Best Tropical Group or Duo of the Year, Best
Tropical New Artist, Tropical Song of the Year, Best Merengue Performance, Best Salsa Performance and Best Traditional Performance.

 Juanes was the biggest winner of night, took home four awards Best Pop Male Artist, Best Music Video, Best Rock Performance, and Pop Song of the Year .
</item 3>

<item 4>
Meg White
Megan Martha "Meg" White (born December 10, 1974) is an American drummer and occasional singer known for her work with Jack White in the Detroit rock duo The
White Stripes.

 On an impulse, she played on Jack's drums in 1997.

 The two decided to form a band and began performing two months later, calling themselves The White Stripes because of their last name and Meg's affinity for
peppermint candy.

 The band quickly became a Detroit underground favorite, before reaching national, then international fame.

 White has been nominated for various awards as a part of the White Stripes, and has received four Grammy Awards.
</item 4>

<item 5>
The Boys Are Back (The Oak Ridge Boys album)
The Boys Are Back is the thirtieth studio album of country music group The Oak Ridge Boys.

 It was released in 2009 under the Spring Hill Music Group label.

 The album marked the group's return to secular country music after releasing gospel albums since 1992.

 The track "Seven Nation Army," a cover of The White Stripes's 2003 song from their album "Elephant", was released as the album's first single.
</item 5>

<item 6>
OK Go videography
The success of OK Go's music first won the band the 14th Annual Webby Special Achievement Award for Film and Video Artist of the Year.

 The video for "This Too Shall Pass" was named both "Video of the Year" and "Best Rock Video" at the 3rd annual UK Music Video Awards.

"This Too Shall Pass" won the LA Film Fest's Audience Award for Best Music Video, UK MVA Awards – Music Video of the Year Winner 2010, among others.
</item 6>

<item 7>
The Foundation (2008), Zac Brown Band’s major-label debut, sold 3.4 million US copies by 2015, earned Grammy and ACM nominations, and won the band a Best New
Artist Grammy. Tevin Campbell’s Babyface-produced “Can We Talk” reached Hot 100 #9, topped the R&B chart for three weeks, went gold, and won a Soul Train award.
John Cena’s 2005 album introduced his entrance theme; Bow Wow’s “Fresh Azim
</item 7>

<item 8>
The White Stripes
The White Stripes were an American rock duo formed in 1997 in Detroit, Michigan.

 The group consisted of Jack White (songwriter, vocals, guitar, piano, and mandolin) and Meg White (drums and vocals).

 After releasing several singles and three albums within the Detroit music scene, The White Stripes rose to prominence in 2002, as part of the garage rock
revival scene.

 Their successful and critically acclaimed albums "White Blood Cells" and "Elephant" drew attention from a large variety of media outlets in the United States
and the United Kingdom, with the single "Seven Nation Army" and its guitar line becoming their signature song.

 The band recorded two more albums, "Get Behind Me Satan" in 2005 and "Icky Thump" in 2007, and dissolved in 2011 after a lengthy hiatus from performing and
recording.
</item 8>

<item 9>
The MTV Best New Artist award began in 1984 as Best New Artist in a Video; renamed in 2007, it briefly honored an artist’s yearly work, then returned to
video-based awards and became Artist to Watch (2013–15). Actor-comedian Shaheed Woods is from Jersey City. BBC Somali leadership shifted among non-Somali
managers. Tanzanian actress Elizabeth Michael won major regional awards. The AMVCAs recognize film and TV; launched in 2013, they are
</item 9>

<item 10>
The collection surveys music albums, artists, songs, and genres across rock, pop, metal, and electronic music. Highlights include Patty Griffin’s 2004 album
*Impossible Dream*; Edward Sharpe and the Magnetic Zeros’ 2013 album and 2010 single; the White Stripes’ rise, breakup, acclaimed *Elephant* (2003), and
Grammy-winning “Seven Nation Army”; and biographies of Meg White and Jack White. Other entries cover releases by Steve Winwood
</item 10>

<item 11>
Grammy Award for Best Female Rap Solo Performance
The Grammy Award for Best Female Rap Solo Performance was an honor presented to female recording artists at the 45th Grammy Awards in 2003 and the 46th Grammy
Awards in 2004 for quality rap solo performances.

 The Grammy Awards, an annual ceremony that was established in 1958 and originally called the Gramophone Awards, are presented by the National Academy of
Recording Arts and Sciences of the United States to "honor artistic achievement, technical proficiency and overall excellence in the recording industry, without
regard to album sales or chart position".
</item 11>

<item 12>
Seven Nation Army
"Seven Nation Army" (also stylized as "7 Nation Army") is a song by American rock duo The White Stripes.

 It was released as the lead single from their fourth studio album, "Elephant", in March 2003, and reached number one on the Modern Rock Tracks—maintaining that
position for three weeks.

 It also became the third best-performing song of the decade on the same chart.

 It was well received commercially as well, and won the Grammy Award for Best Rock Song.
</item 12>

<item 13>
The selections survey music history across patriotic songs and anthem protests; reggae, country, jazz, rock, pop, R&B, and electronic music; and radio programs,
awards, and chart milestones. They profile artists including Cedric Myton, Florence Welch, Steve Winwood, and George Thorogood, and highlight releases by IU,
S.H.E, BT, Icehouse, and others. Notable achievements include Grammy and award wins, platinum and multi-million sales, chart-topping singles,
</item 13>

<item 14>
Paul Epworth
Paul Richard Epworth (born 25 July 1974 in Bishop's Stortford, Hertfordshire) is an English music producer, musician, and songwriter.

 His production and writing credits include Adele, Rihanna, and Maxïmo Park amongst many others.

 On 12 February 2012 at the 54th Grammy Awards, Epworth won four Grammy Awards for Producer of the Year, Album of the Year (Adele's "21"), and Song of the Year
and Record of the Year (for "Rolling in the Deep").

 He won the Academy Award for Best Original Song alongside Adele, for "Skyfall".

 His sister Mary Epworth is a singer and songwriter.

 He is a member of the Music Producers Guild.

 He also has a record label, Wolf Tone, whose artists include Glass Animals, Rosie Lowe and Plaitum.

 He has won 'Producer of the Year' at the BRIT Awards three times, the most recent in 2015.

 At the 59th Grammy Awards in 2017, Epworth won a Grammy for Album of the Year for his work on Adele's 25".
</item 14>

<item 15>
Seven (Poco album)
Seven is the sixth studio album (seventh overall) by American country rock band Poco.

 It is the first album they made after leader Richie Furay left the band.

 The front cover was designed by Phil Hartman.
</item 15>

<item 16>
Robert Glasper
Robert Glasper (born April 6, 1978, in Houston, Texas) is an American pianist and record producer.

 He has been nominated for 6 Grammys, has won 3 Grammy Awards and is currently nominated for an Emmy Award.

 His 2012 album "Black Radio" won the Grammy Award for Best R&B Album at the 55th Grammy Awards.

 His 2014 album "Black Radio 2" won the Grammy Award for Best Traditional R&B Performance at the 56th Grammy Awards.

 The song "These Walls" from Kendrick Lamar's album "To Pimp A Butterfly" won Best Rap/Sung Collaboration at the 57th Grammy Awards, on which Glasper plays
keys.

 The soundtrack for the film "Miles Ahead" won Best Soundtrack Compilation at the 58th Grammy Awards, for which Glasper was a producer.

 The song "Letter To The Free", written with Common, is nominated for an Emmy Award for Best Original Song in the Ava Duvernay documentary film "13th" (Netflix)
at the 2017 Emmys.
</item 16>

<item 17>
BT’s Grammy-nominated *These Hopeful Machines* (2010) was a two-disc electronic album with guest vocalists; it spawned shortened and remix editions.
AlunaGeorge’s *I Remember* (2016) featured several collaborators, and its Popcaan-assisted single “I’m in Control” reached UK No. 39. Berlin’s *Pleasure Victim*
(1982/83), marking Terri Nunn’s return, became their best-selling, platinum-certified
</item 17>

<item 18>
Robson & Jerome’s 1995 debut topped the UK chart, selling 2.04 million copies; its 42-day record for reaching two million lasted until Adele’s *25*. Forbes’
Beatles tribute won Sweden’s 1977 selection but finished last at Eurovision. Dylan’s 1978 “Baby, Stop Crying” reached UK #13. Jobim’s “Corcovado” became “Quiet
Nights of Quiet Stars”; Andy Williams and Kitty Kallen recorded it. “
</item 18>

<item 19>
Late Night Tales: The Flaming Lips
Late Night Tales: The Flaming Lips is a compilation album compiled by the members of The Flaming Lips, featuring songs by various artists.

 The album was released on March 7, 2005 and it features one new Flaming Lips recording, a cover of the White Stripes' "Seven Nation Army".
</item 19>

<item 20>
7 Seconds (film)
7 Seconds is a 2005 American crime film directed by Simon Fellows, starring Wesley Snipes and Tamzin Outhwaite.

 The film was released on Direct-to-DVD in the United States on June 28, 2005.

 The title refers to the timers at the beginning of the film, which are set at 00:07 (7 seconds).
</item 20>
=== END ITEM id=0e04b1367b28c65f ===
