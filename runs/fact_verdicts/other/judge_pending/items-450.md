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

=== ITEM id=3268e7f461322324 ===
Gold sentences and facts:
Sentence 0: Only Mexico , Italy , France , Germany ( West Germany until shortly after the 1990 World Cup ) and Brazil have hosted the event on two occasions . Mexico City 's Estadio Azteca and Rio de Janeiro 's Maracanã are the only venues ever to have hosted two FIFA World Cup finals . Only the 2002 FIFA World Cup had more than one host , being split between Japan and South Korea .
  Fact 0.0: Only Mexico has hosted the event on two occasions.
  Fact 0.1: Only Italy has hosted the event on two occasions.
  Fact 0.2: Only France has hosted the event on two occasions.
  Fact 0.3: Only Germany has hosted the event on two occasions.
  Fact 0.4: Only Brazil has hosted the event on two occasions.
  Fact 0.5: Germany's hosting covers West Germany until shortly after the 1990 World Cup.
  Fact 0.6: Mexico City's Estadio Azteca is one of the only venues ever to have hosted two FIFA World Cup finals.
  Fact 0.7: Rio de Janeiro's Maracanã is one of the only venues ever to have hosted two FIFA World Cup finals.
  Fact 0.8: Estadio Azteca and the Maracanã are the only venues ever to have hosted two FIFA World Cup finals.
  Fact 0.9: Only the 2002 FIFA World Cup had more than one host.
  Fact 0.10: The 2002 FIFA World Cup was split between Japan and South Korea.

Retrieved items:
<item 1>
FIFA World Cup hosts
Again , there was only one round of voting , with England defeating West Germany for the hosting position . Results : England , 34 votes West Germany , 27 votes
Spain withdrew 1970 FIFA World Cup ( edit ) Main article : 1970 FIFA World Cup Bids : Argentina Australia Colombia Japan Mexico Peru The FIFA Congress convened
in Tokyo , Japan on 8 October 1964 . One round of voting saw Mexico win the hosting duties over Argentina . Results : Mexico , 56 votes Argentina , 32 votes
Australia withdrew Colombia withdrew Japan withdrew Peru withdrew 1974 , 1978 , 1982 FIFA World Cups ( edit ) Main articles : 1974 FIFA World Cup , 1978 FIFA
World Cup , and 1982 FIFA World Cup Three hosts for the 1974 , 1978 , and 1982 World Cups were chosen in London , England on 6 July 1966 by the FIFA Congress .
Spain and West Germany , both facing each other in the running for hosting duties for the 1974 and 1982 World Cups , agreed to give one another a hosting job .
</item 1>

<item 2>
FIFA World Cup hosts
1962 1966 1970 1978 1982 1986 1990 1994 1998 2002 2006 2014 2018 Seedings 1998 2002 2006 2014 2018 Broadcasters 1998 2002 2006 2014 2018 Bids 2014 2018 and 2022
2026 2030 Records and statistics All - time table Goalscorers top goalscorers finals goalscorers hat - tricks own goals Penalty shoot - outs Player appearances
Red cards Referees Team appearances Teams with no appearances Miscellaneous Awards Balls Economics Final draw History Hosts Mascots Official films Official
songs Organisers Trophy Video games Notes : There was no qualification for the 1930 World Cup as places were given by invitation only . In 1950 , there was no
final ; the article is about the decisive match of the final group stage .
</item 2>

<item 3>
FIFA World Cup hosts
Both Argentina and Uruguay thus boycotted the tournament . The first tournament following World War II , held in Brazil in 1950 , had three teams withdraw due
to either financial problems or disagreements with the organization . To avoid any future boycotts or controversy , FIFA began a pattern of alternation between
the Americas and Europe , which continued until the 2002 FIFA World Cup in Asia . The system evolved so that the host country is now chosen in a vote by FIFA 's
Council ( former Executive Committee ) . This is done under an exhaustive ballot system . The decision is currently made roughly seven years in advance of the
tournament , though the hosts for the 2022 tournament were chosen at the same time as those for the 2018 tournament . Only Mexico , Italy , France , Germany (
West Germany until shortly after the 1990 World Cup ) and Brazil have hosted the event on two occasions . Mexico City 's Estadio Azteca and Rio de Janeiro 's
Maracanã are the only venues ever to have hosted two FIFA World Cup finals . Only the 2002 FIFA World Cup had more than one host , being split between Japan and
South Korea .
</item 3>

<item 4>
FIFA World Cup hosts
9 2.1 Champion England 1966 6 5 0 92 % 11 8 1.3 1.8 Champion Italy 1934 5 0 90 % 12 9 1.8 2.4 5 Champion West Germany 7 6 0 86 % 13 9 1.3 1.9 6 Champion
Argentina 1978 7 5 79 % 15 9 1.3 2.1 7 Runner - up Brazil 1950 6 75 % 22 6 16 2.7 3.7 8 Runner - up Sweden 1958 6 75 % 12 7 5 0.8 9 Third place Italy 1990 7 6 0
93 % 10 8 1.1 1.4 10 Third place Germany 2006 7 5 79 % 14 6 8 1.1 11 Third place Chile 1962 6 0 67 % 10 8 0.33 1.
</item 4>

<item 5>
FIFA World Cup hosts
The vote was held in Zürich ( for the third straight time ) on 4 July 1988 . The United States won the bid by receiving a little over half of the votes by the
Exco members . Results : United States , 10 votes Morocco , 7 votes Brazil , 2 votes Chile withdrew 1998 FIFA World Cup ( edit ) Main article : 1998 FIFA World
Cup Bids : England France Germany Morocco Switzerland This vote was held in Zürich for the fourth straight time on 1 July 1992 . Only one round of voting was
required to have France assume the hosting job over Morocco . Result : France , 12 votes Morocco , 7 votes Switzerland withdrew England withdrew Germany
withdrew 2002 FIFA World Cup ( edit ) Main article : 2002 FIFA World Cup Bids : South Korea / Japan Mexico On 31 May 1996 , the hosting selection meeting was
held in Zürich for the fifth straight time . A joint bid was formed between Japan and South Korea , and the bid was `` voted by acclamation '' , an oral vote
without ballots . The first joint bid of the World Cup was approved , edging out Mexico .
</item 5>

<item 6>
FIFA World Cup hosts
For the 2022 World Cup bidding process , this meant that bids from South America and Europe were not allowed . Also , FIFA formally allowed joint bids once more
( after they were banned in 2002 ) , due to there being only one organizing committee per joint bid , unlike Korea / Japan , which had two different organizing
committees . Countries that announced their interest included Australia , England , Indonesia , Japan , Qatar , Russia , South Korea , United States , the joint
bid of Spain and Portugal and the joint bid of Belgium and Netherlands . The hosts for both World Cups were announced by the FIFA Executive Committee on 2
December 2010 . Russia was selected to host the 2018 FIFA World Cup , making it the first time that the World Cup will be hosted in Eastern Europe and making it
the biggest country geographically to host the World Cup . Qatar was selected to host the 2022 FIFA World Cup , making it the first time a World Cup will be
held in the Middle East and the second time in Asia . Also , the decision made it the smallest country geographically to host the World Cup .
</item 6>

<item 7>
FIFA World Cup hosts
^ Jump up to : Joint bid by Libya and Tunisia . Host country performances ( edit ) Further information : National team appearances in the FIFA World Cup It is
widely considered that home advantage is common in the World Cup , with the host team usually performing above average . Of the eight countries that have won
the tournament , only Brazil and Spain were not champions at home , and both England and France had their only titles as hosts . Further , Sweden got to its
only final as hosts of the 1958 tournament , and only the Swedes and Brazilians finished as runner - up in home soil . The host country reached the semi-finals
thirteen times in twenty tournaments , and both Chile and South Korea had their only finishes on the top four at home . Only South Africa in 2010 managed to not
go past the group stage . # Performance Team Year Pld Win % GF GA GD GD / M GF / M Champion Uruguay 1930 0 0 100 % 15 12 3.8 Champion France 1998 7 6 0 93 % 15
13 1.9 2.
</item 7>

<item 8>
FIFA World Cup hosts
( PDF ) . PricewaterhouseCoopers . May 2010 . pp. 6 -- 7 . Retrieved 2 August 2014 . Jump up ^ Smallwood , John ( 11 June 2014 ) . `` Ultimate home field
advantage : Host nation luck '' . Philadelphia Daily News . Retrieved 2 August 2014 . External links ( edit ) FIFA World Cup Host Announcement Decision ( PDF )
FIFA World Cup hosts 1930 : Uruguay 1934 : Italy 1938 : France 1950 : Brazil 1954 : Switzerland 1958 : Sweden 1962 : Chile 1966 : England 1970 : Mexico 1974 :
West Germany 1978 : Argentina 1982 : Spain 1986 : Mexico 1990 : Italy 1994 : United States 1998 : France 2002 : South Korea & Japan 2006 : Germany 2010 : South
Africa 2014 : Brazil 2018 : Russia 2022 : Qatar FIFA World Cup Tournaments Uruguay 1930 Italy 1934 France 1938 Brazil 1950 Switzerland 1954 Sweden 1958 Chile
1962 England
</item 8>

<item 9>
FIFA World Cup hosts
33 1.3 12 Fourth place South Korea 2002 7 57 % 8 6 0.3 1.1 13 Fourth place Brazil 2014 7 57 % 11 14 − 3 − 0.4 1.57 14 Quarter - final Mexico 1986 5 0 80 % 6 0.8
15 Quarter - final Mexico 1970 63 % 6 0.5 1.5 16 Quarter - final Switzerland 1954 0 50 % 11 11 0 0 2.8 17 Quarter - final France 1938 0 50 % 0 0 18 Second round
Spain 1982 5 40 % 5 − 1 − 0.2 0.8 19 Round of 16 Japan 2002 63 % 5 0.5 1.25 20 Round of 16 United States 1994 38 % − 1 − 0.3 0.8 21 Group stage South Africa 50
% 5 − 2 − 0.
</item 9>

<item 10>
FIFA World Cup hosts
FIFA World Cup bids 1930 Hungary Italy Netherlands Spain Sweden Uruguay 1934 Italy Sweden 1938 Argentina France Germany 1942 Brazil Germany 1946 None 1950
Brazil 1954 Switzerland 1958 Sweden 1962 Argentina Chile West Germany 1966 England West Germany Spain 1970 Argentina Mexico Italy Netherlands Spain West Germany
1978 Argentina Mexico 1982 Spain West Germany 1986 Canada Colombia Mexico United States 1990 Austria England France Greece Italy Soviet Union West Germany
Yugoslavia 1994 Brazil Morocco United States 1998 France Morocco Switzerland 2002 Japan -- South Korea Mexico 2006 Brazil England Germany Morocco South Africa
Egypt Libya -- Tunisia Morocco Nigeria South Africa 2014 Brazil Colombia 2018 Belgium -- Netherlands England Portugal -- Spain Russia 2022 Australia Japan Qatar
South Korea United States 2026 Canada -- Mexico -- United States Morocco 2030 Argentina -- Paraguay -- Uruguay England Notes : Bold entries are those chosen as
hosts Event cancelled due to World War II Colombia withdrew after being award event , which was re-awarded to Mexico Retrieved from ``
https://en.wikipedia.org/w/index.
</item 10>

<item 11>
FIFA World Cup hosts
FIFA World Cup hosts - wikipedia FIFA World Cup hosts Jump to : navigation , search Map of FIFA World Cup final hosts , 1930 -- 2014 . Dark green : twice ;
middle green : once ; light green : planned until 2022 Sixteen countries have been FIFA World Cup hosts in the competition 's twenty tournaments since the
inaugural World Cup in 1930 . The organization at first awarded hosting to countries at meetings of FIFA 's congress . The choice of location was controversial
in the earliest tournaments , given the three - week boat journey between South America and Europe , the two centers of strength in football at the time . The
decision to hold the first cup in Uruguay , for example , led to only four European nations competing . The next two World Cups were both held in Europe . The
decision to hold the second of these , the 1938 FIFA World Cup , in France was controversial , as the South American countries had been led to understand that
the World Cup would rotate between the two continents . Both Argentina and Uruguay thus boycotted the tournament .
</item 11>

<item 12>
FIFA World Cup hosts
A call for bids was sent out again , and FIFA received intent from three nations : Canada Mexico United States In Zürich on 20 May 1983 , Mexico won the bidding
unanimously as voted by the Executive Committee , for the first time in FIFA World Cup bidding history ( except those nations who bid unopposed ) . Results :
Mexico unanimous vote United States 0 votes Canada 0 votes 1990 FIFA World Cup ( edit ) Main article : 1990 FIFA World Cup Bids : Austria England France Greece
Iran Italy Soviet Union West Germany Yugoslavia Except Italy and the Soviet Union , all nations withdrew before the vote , which was to be conducted by Exco in
Zürich on 19 May 1984 . Once again , only one round of voting was required , as Italy won more votes than the Soviet Union . Results : Italy , 11 votes Soviet
Union , 5 votes Austria withdrew England withdrew France withdrew Greece withdrew Iran withdrew West Germany withdrew Yugoslavia withdrew 1994 FIFA World Cup (
edit ) Main article : 1994 FIFA World Cup Bids : Brazil Morocco United States Chile Despite having three nations bidding for host duties , voting only took one
round .
</item 12>

<item 13>
FIFA World Cup hosts
1962 , 1966 , 1974 , 1982 , 2006 Argentina 5 1938 , 1962 , 1970 , 1978 , 2030 Mexico 1970 , 1978 , 1986 , 2002 , 2026 Morocco 1994 , 1998 , 2006 , 2010 , 2026
Spain 1930 , 1966 , 1974 , 1982 , 2018 Brazil 1950 , 1994 , 2006 , 2014 England 1966 , 1990 , 2006 , 2018 United States 1986 , 1994 , 2022 , 2026 Italy 1930 ,
1934 , 1990 Japan 1970 , 2002 , 2022 Canada 1986 , 2026 Chile 1962 , 2014 Colombia 1986 , 2014 France 1938 , 1998 Netherlands 1930 , 2018 Russia 1990 , 2018
South Africa 2006 , 2010 South Korea 2002 , 2022 Switzerland 1954 ,
</item 13>

<item 14>
FIFA World Cup hosts
The FIFA Executive Committee confirmed it as the host country on 30 October 2007 by a unanimous decision . Result : 2014 FIFA bidding ( majority 12 votes )
Bidders Votes Round 1 Round 2 Brazil N / A N / A Argentina Withdrew Colombia Withdrew 2018 and 2022 FIFA World Cups ( edit ) Further information : 2018 and 2022
FIFA World Cup bids , 2018 FIFA World Cup , and 2022 FIFA World Cup 2018 Bids : Belgium / Netherlands England Spain / Portugal Russia 2022 Bids : Australia
Japan South Korea Qatar United States Wikinews has related news : FIFA receives eleven bids for 2018 and 2022 World Cups FIFA announced on 29 October 2007 that
it will no longer continue with its continental rotation policy , implemented after the 2006 World Cup host selection . The newest host selection policy is that
any country may bid for a World Cup , provided that their continental confederation has not hosted either of the past two World Cups . For the 2018 World Cup
bidding process , this meant that bids from Africa and South America were not allowed .
</item 14>

<item 15>
FIFA World Cup hosts
2010 South Korea 2002 , 2022 Switzerland 1954 , 1998 Uruguay 1930 , 2030 Australia 2022 Belgium 2018 Egypt Greece 1990 Hungary 1930 Iran 1990 Libya Paraguay
2030 Portugal 2018 Qatar 2022 Sweden 1958 Tunisia ^ Jump up to : Bid by West Germany , which was joined by East Germany in 1990 to form the reunified nation of
Germany . ^ Jump up to : Joint bid by Argentina , Paraguay and Uruguay . ^ Jump up to : Colombia was originally chosen to host the 1986 World Cup , but withdrew
from hosting due to economic concerns . After a second bidding , Mexico was selected as the replacement host . ^ Jump up to : Joint bid by Canada , Mexico and
the United States . ^ Jump up to : Joint bid by Portugal and Spain . ^ Jump up to : Joint bid by Japan and South Korea . ^ Jump up to : Joint bid by Belgium and
the Netherlands . Jump up ^ Bid by the Soviet Union , which dissolved into multiple countries in 1991 and whose records are inherited by Russia .
</item 15>

<item 16>
FIFA World Cup hosts
1 Accusations of bribery 21 2026 FIFA World Cup 22 2030 FIFA World Cup 23 2034 FIFA World Cup 24 Total bids by country 25 Host country performances 26
References 27 External links List of hosts ( edit ) Year Host Continent Winner 1930 Uruguay South America Uruguay 1934 Italy Europe Italy 1938 France Europe
Italy 1942 Cancelled due to World War II 1946 Cancelled due to World War II 1950 Brazil South America Uruguay 1954 Switzerland Europe West Germany 1958 Sweden
Europe Brazil 1962 Chile South America Brazil 1966 England Europe England 1970 Mexico North America Brazil West Germany Europe West Germany 1978 Argentina South
America Argentina 1982 Spain Europe Italy 1986 Mexico North America Argentina 1990 Italy Europe West Germany 1994 United States North America Brazil 1998 France
Europe France 2002 South Korea / Japan Asia Brazil 2006 Germany Europe Italy South Africa Africa Spain 2014 Brazil South America Germany 2018 Russia Europe 2022
Qatar Asia 2026 TBD 2030 TBD 1930 FIFA World Cup ( edit ) Main article : 1930 FIFA World Cup Bids : Hungary Italy
</item 16>

<item 17>
FIFA World Cup hosts
Contents ( hide ) 1 List of hosts 2 1930 FIFA World Cup 3 1934 FIFA World Cup 4 1938 FIFA World Cup 5 Cancelled FIFA World Cups 1942 and 1946 6 1950 and 1954
FIFA World Cups 6.1 1949 bid 6.2 1951 bid 7 1958 FIFA World Cup 8 1962 FIFA World Cup 9 1966 FIFA World Cup 10 1970 FIFA World Cup 11 1974 , 1978 , 1982 FIFA
World Cups 11.1 1974 results 11.2 1978 results 11.3 1982 results 12 1986 FIFA World Cup 13 1990 FIFA World Cup 14 1994 FIFA World Cup 15 1998 FIFA World Cup 16
2002 FIFA World Cup 17 2006 FIFA World Cup 17.1 Controversy 18 2010 FIFA World Cup 18.1 Controversy 19 2014 FIFA World Cup 20 2018 and 2022 FIFA World Cups 20.1
Accusations of bribery 21
</item 17>

<item 18>
FIFA World Cup hosts
1938 Brazil 1950 Switzerland 1954 Sweden 1958 Chile 1962 England 1966 Mexico 1970 West Germany 1974 Argentina 1978 Spain 1982 Mexico 1986 Italy 1990 United
States 1994 France 1998 South Korea / Japan 2002 Germany 2006 South Africa 2010 Brazil 2014 Russia 2018 Qatar 2022 2026 2030 2034 Qualification 1930 1934 1938
1950 1954 1958 1962 1966 1970 1978 1982 1986 1990 1994 1998 2002 2006 2014 2018 Finals 1930 1934 1938 1950 1954 1958 1962 1966 1970 1978 1982 1986 1990 1994
1998 2002 2006 2014 2018 Squads 1930 1934 1938 1950 1954 1958 1962 1966 1970 1978 1982 1986
</item 18>

<item 19>
FIFA World Cup hosts
The first joint bid of the World Cup was approved , edging out Mexico . Results : South Korea / Japan ( joint bid , voted by acclamation ) Mexico The 2002 FIFA
World Cup was co-hosted in Asia for the first time by South Korea and Japan ( the final was held in Japan ) . Initially , the two Asian countries were
competitors in the bidding process . But just before the vote , they agreed with FIFA to co-host the event . However , the rivalry and distance between them led
to organizational and logistical problems . FIFA has said that co-hosting is not likely to happen again , and in 2004 officially stated that its statutes did
not allow co-hosting bids . 2006 FIFA World Cup ( edit ) Main article : 2006 FIFA World Cup Bids : Brazil England Germany Morocco South Africa On 6 July 2000 ,
the host selection meeting was held for the sixth straight time in Zürich . Brazil withdrew its bid three days before the vote , and the field was narrowed to
four . This was the first selection in which more than one vote round was required . Three votes were eventually needed .
</item 19>

<item 20>
FIFA World Cup hosts
BBC SPORT. 29 October 2007 . Jump up ^ `` Blatter announces what 's to come '' . FIFA. 7 June 2010 . Archived from the original on 30 April 2011 . Jump up ^ ``
Iberian threat to England 's 2018 World Cup bid '' . ESPNsoccernet. 27 November 2007 . Jump up ^ `` Australia Drops Out of Race to Host 2018 World Cup '' . BBC
. 10 June 2010 . Jump up ^ `` Russia and Qatar to host 2018 and 2022 FIFA World Cups , respectively '' . FIFA. 2 December 2010 . Jump up ^ `` Temarii to appeal
against suspension '' . ESPN . 30 November 2010 . Jump up ^ `` Valcke denies 2022 ' bought ' claim '' . BBC News . 30 May 2011 . Jump up ^ Sports Illustrated ,
`` Sorry Soccer '' , 23 May 2011 , p. 16 . Jump up ^ `` FIFA tight - lipped over whistleblower '' . Al Jazeera. 11 July 2011 .
</item 20>
=== END ITEM id=3268e7f461322324 ===

=== ITEM id=63fa28148a045d62 ===
Gold sentences and facts:
Sentence 0: The Second Battle of Guam (21 July – 10 August 1944) was the American recapture of the Japanese-held island of Guam, a U.S. territory in the Mariana Islands captured by the Japanese from the U.S. in the 1941 First Battle of Guam during the Pacific campaign of World War II.
  Fact 0.0: The Second Battle of Guam was fought from 21 July to 10 August 1944.
  Fact 0.1: The Second Battle of Guam was the American recapture of the Japanese-held island of Guam.
  Fact 0.2: Guam is a U.S. territory in the Mariana Islands.
  Fact 0.3: Japan captured Guam from the U.S. in the 1941 First Battle of Guam.
  Fact 0.4: The Second Battle of Guam took place during the Pacific campaign of World War II.
Sentence 1: The Battle of Antietam , also known as the Battle of Sharpsburg, particularly in the South, was fought on September 17, 1862, near Sharpsburg, Maryland and Antietam Creek as part of the Maryland Campaign.
  Fact 1.0: The Battle of Antietam was also known as the Battle of Sharpsburg, particularly in the South.
  Fact 1.1: The Battle of Antietam was fought on September 17, 1862.
  Fact 1.2: The Battle of Antietam was fought near Sharpsburg, Maryland.
  Fact 1.3: The Battle of Antietam was fought near Antietam Creek.
  Fact 1.4: The Battle of Antietam was part of the Maryland Campaign.

Retrieved items:
<item 1>
Battle of Manila (1898)
The Battle of Manila, sometimes called the Mock Battle of Manila, was a land engagement which took place in Manila on August 13, 1898, at the end of the
Spanish–American War, four months after the decisive victory by Commodore Dewey's Asiatic Squadron at the Battle of Manila Bay.

 The belligerents were Spanish forces led by Governor-General of the Philippines Fermín Jáudenes, and American forces led by United States Army Brigadier
General Wesley Merritt and United States Navy Commodore George Dewey.

 American forces were supported by units of the Philippine Revolutionary Army, led by Emilio Aguinaldo.
</item 1>

<item 2>
Elective Governor Acts of 1968
The acts were seen as a breakthrough for political reform both in Guam and the Virgin Islands.

 The Guam act was controversial, however, for authorizing federal auditing of the territory's accounts by the Interior Department—a practice that remained in
place as of 1995.
</item 2>

<item 3>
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
</item 3>

<item 4>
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
</item 4>

<item 5>
Battle of Guam (1944)
The Second Battle of Guam (21 July – 10 August 1944) was the American recapture of the Japanese-held island of Guam, a U.S. territory in the Mariana Islands
captured by the Japanese from the U.S. in the 1941 First Battle of Guam during the Pacific campaign of World War II.
</item 5>

<item 6>
Battle of Manila (1945)
The Battle of Manila (February 3, 1945 – March 3, 1945) was a major battle of the Philippine campaign of 1944-45, during the Second World War.

 It was fought by American and Filipino forces against Japanese troops in Manila, the capital city of the Philippines.

 The month-long battle, which resulted in the death of over 100,000 civilians and the complete devastation of the city, was the scene of the worst urban
fighting in the Pacific theater.

 Japanese forces committed mass murder against Filipino civilians during the battle.

 Along with massive loss of life, the battle also destroyed architectural and cultural heritage dating back to the city's foundation.

 The battle ended the almost three years of Japanese military occupation in the Philippines (1942–1945).

 The city's capture was marked as General Douglas MacArthur's key to victory in the campaign of reconquest.
</item 6>

<item 7>
Battle of Malvern Hill
The Battle of Malvern Hill, also known as the Battle of Poindexter's Farm, was fought on July 1, 1862 between the Confederate Army of Northern Virginia, led by
Gen. Robert E. Lee, and the Union Army of the Potomac under Maj. Gen. George B. McClellan.

 It was the final battle of the Seven Days Battles during the American Civil War, taking place on a 130 ft elevation of land known as Malvern Hill, near the
Confederate capital of Richmond, Virginia and just one mile (1.6 km) from the James River.

 Including inactive reserves, more than fifty thousand soldiers from each side took part, using more than two hundred pieces of artillery and three warships.
</item 7>

<item 8>
Battle of Attu
The Battle of Attu, which took place from 11–30 May 1943, was a battle fought between forces of the United States, aided by Canadian reconnaissance and
fighter-bomber support, and the Empire of Japan on Attu Island off the coast of the Territory of Alaska as part of the Aleutian Islands Campaign during the
American Theater and the Pacific Theater and was the only land battle of World War II fought on incorporated territory of the United States.

 It is also the only land battle in which Japanese and American forces fought in Arctic conditions.
</item 8>

<item 9>
Battle of Gaines's Mill
The Battle of Gaines's Mill, sometimes known as the First Battle of Cold Harbor or the Battle of Chickahominy River, took place on June 27, 1862, in Hanover
County, Virginia, as the third of the Seven Days Battles (Peninsula Campaign) of the American Civil War.

 Following the inconclusive Battle of Beaver Dam Creek (Mechanicsville) the previous day, Confederate General Robert E. Lee renewed his attacks against the
right flank of the Union Army, relatively isolated on the northern side of the Chickahominy River.

 There, Brig. Gen. Fitz John Porter's V Corps had established a strong defensive line behind Boatswain's Swamp.

 Lee's force was destined to launch the largest Confederate attack of the war, about 57,000 men in six divisions.

 Porter's reinforced V Corps held fast for the afternoon as the Confederates attacked in a disjointed manner, first with the division of Maj. Gen. A.P. Hill,
then Maj. Gen. Richard S. Ewell, suffering heavy casualties.

 The arrival of Maj. Gen. Stonewall Jackson's command was delayed, preventing the full concentration of Confederate force before Porter received some
reinforcements from the VI Corps.
</item 9>

<item 10>
Maryland Campaign
The Maryland Campaign—or Antietam Campaign—occurred September 4–20, 1862, during the American Civil War.

 Confederate Gen. Robert E. Lee's first invasion of the North was repulsed by the Army of the Potomac under Maj. Gen. George B. McClellan, who moved to
intercept Lee and his Army of Northern Virginia and eventually attacked it near Sharpsburg, Maryland.

 The resulting Battle of Antietam was the bloodiest single-day battle in American history and is widely considered one of the major turning points of the war.
</item 10>

<item 11>
Battle of Antietam
The Battle of Antietam , also known as the Battle of Sharpsburg, particularly in the South, was fought on September 17, 1862, near Sharpsburg, Maryland and
Antietam Creek as part of the Maryland Campaign.

 It was the first field army–level engagement in the Eastern Theater of the American Civil War to take place on Union soil and is the bloodiest single-day
battle in American history, with a combined tally of 22,717 dead, wounded, or missing.
</item 11>

<item 12>
Elective Governor Acts of 1968
The Elective Governor Acts of 1968 are a pair of acts passed by the 90th United States Congress in 1968, which provide for the Governor of the U.S. Virgin
Islands and the Governor of Guam to be popularly elected, rather than appointed as they had been up to that point.

 The two acts are individually titled the Virgin Islands Elective Governor Act (Pub.L.

 90-496, 82 Stat.

 837, passed 23 August 1968) and the Guam Elective Governor Act (Pub.L.

 90-497, 82 Stat.

 842, passed 1 September 1968).

 The impetus for the acts came from extensive lobbying efforts by both Guamanians and Virgin Islanders.

 The Guam Legislature, led by Speaker Antonio Borja Won Pat, had begun lobbying Congress for popular elections in 1962.

 In the Virgin Islands, the act stemmed from the recommendations of the territory's first Constitutional Convention in 1964–5, which included the popular
election of the governor.

 The acts were seen as a breakthrough for political reform both in Guam and the Virgin Islands.
</item 12>

<item 13>
Battle of Glendale (Skye)
The Battle of Glendale was a battle fought on the Inner Hebridean island of Skye, between the MacDonalds of Sleat and the MacDonalds of Clanranald, against the
MacLeods of Harris and Dunvegan and the MacLeods of Lewis.

 According to MacLeod tradition preserved in the early 19th century, the battle was fought in about the year 1490; yet it has been recently suggested that the
battle more likely took place sometime after 1513.

 MacLeod tradition records that the battle was the 'most tremendous battle' that the clan ever fought—although the clan was victorious, it never fully recovered
from its severe losses.

 MacLeod tradition relates how the MacDonalds originally had the upper hand during the conflict, but when the MacLeod's sacred Fairy Flag was unfurled the
MacLeods gained heart and won the battle.
</item 13>

<item 14>
Second Battle of Fort Wagner
The Second Battle of Fort Wagner, also known as the Second Assault on Morris Island or the Battle of Fort Wagner, Morris Island, was fought on July 18, 1863,
during the American Civil War.

 Union Army troops commanded by Brig. Gen. Quincy Gillmore, launched an unsuccessful assault on the Confederate fortress of Fort Wagner, which protected Morris
Island, south of Charleston Harbor.

 The battle came one week after the First Battle of Fort Wagner.
</item 14>

<item 15>
Battle of Okinawa
The Battle of Okinawa (Japanese: 沖縄戦 , Hepburn: Okinawa-sen ) (Okinawan: 沖縄戦 , "Uchinaa ikusa " ), codenamed Operation Iceberg, was a major battle of the
Pacific War fought on the island of Okinawa by United States Marine and Army forces against the Imperial Japanese Army and included the largest amphibious
assault in the Pacific War during World War II, the April 1, 1945, invasion of Okinawa itself.

 The 82-day battle lasted from April 1 until June 22, 1945.

 After a long campaign of island hopping, the Allies were planning to use Okinawa, a large island only 340 mi away from mainland Japan, as a base for air
operations for the planned invasion of the Japanese home islands.
</item 15>

<item 16>
William K. MacNulty
William Kirk MacNulty (May 22, 1892 - August 3, 1964) was a U. S. Marine with a long and distinguished record.

 He was a young U.S. Marine Corps Second Lieutenant during World War One and saw action at the Battle of the Argonne Forest.

 He served as a captain during the Second U.S. Nicaraguan Campaign (1926–33).

 During the Second World War as Lieutenant Colonel he commanded the U.S. Marine Corps defense of Guam against overwhelming Imperial Japanese forces during the
First Battle of Guam.

 He was incarcerated by the Japanese as a prisoners of war.

 He was promoted to Brigadier General during captivity and retired from military service in 1946.

 He is buried at the Golden Gate National Cemetery in San Bruno, San Mateo County, California.
</item 16>

<item 17>
Battle of Guam (1941)
The First Battle of Guam was an engagement during the Pacific War in World War II, and took place from 8 December to 10 December 1941 on Guam in the Mariana
Islands between Japan and the United States.

 The American garrison was defeated by Japanese forces on 10 December, which resulted in an occupation until the Second Battle of Guam in 1944.
</item 17>

<item 18>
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
</item 18>

<item 19>
Battle of Saipan
The Battle of Saipan was a battle of the Pacific campaign of World War II, fought on the island of Saipan in the Mariana Islands from 15 June to 9 July 1944.

 The Allied invasion fleet embarking the expeditionary forces left Pearl Harbor on 5 June 1944, the day before Operation Overlord in Europe was launched.

 The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division, commanded by Lieutenant General Holland Smith, defeated the 43rd
Infantry Division of the Imperial Japanese Army, commanded by Lieutenant General Yoshitsugu Saito.
</item 19>

<item 20>
Battle of Port Republic
The Battle of Port Republic was fought on June 9, 1862, in Rockingham County, Virginia, as part of Confederate Army Maj. Gen. Thomas J. "Stonewall" Jackson's
campaign through the Shenandoah Valley during the American Civil War.

 Port Republic was a fierce contest between two equally determined foes and was the most costly battle fought by Jackson's Army of the Valley during its
campaign.

 Together, the battles of Cross Keys (fought the previous day) and Port Republic were the decisive victories in Jackson's Valley Campaign, forcing the Union
armies to retreat and leaving Jackson free to reinforce Gen. Robert E. Lee for the Seven Days Battles outside Richmond, Virginia.
</item 20>
=== END ITEM id=63fa28148a045d62 ===

=== ITEM id=97c51db1ca58e9d0 ===
Gold sentences and facts:
Sentence 0: Erving Goffman (11 June 1922 – 19 November 1982) was a Canadian-American sociologist and writer, considered by some "the most influential American sociologist of the twentieth century".
  Fact 0.0: Erving Goffman was born on 11 June 1922.
  Fact 0.1: Erving Goffman died on 19 November 1982.
  Fact 0.2: Erving Goffman was a Canadian-American sociologist.
  Fact 0.3: Erving Goffman was a writer.
  Fact 0.4: Some consider Erving Goffman the most influential American sociologist of the twentieth century.
Sentence 1:  In 2007 he was listed by "The Times Higher Education Guide" as the sixth most-cited author in the humanities and social sciences, behind Anthony Giddens, Pierre Bourdieu and Michel Foucault, and ahead of Jürgen Habermas.
  Fact 1.0: In 2007 Erving Goffman was listed by The Times Higher Education Guide.
  Fact 1.1: The Times Higher Education Guide listed Goffman as the sixth most-cited author in the humanities and social sciences in 2007.
  Fact 1.2: In that 2007 listing, Anthony Giddens, Pierre Bourdieu and Michel Foucault were ranked ahead of Goffman.
  Fact 1.3: In that 2007 listing, Goffman was ranked ahead of Jürgen Habermas.
Sentence 2: Paul-Michel Foucault (15 October 1926 – 25 June 1984), generally known as Michel Foucault (] ), was a French philosopher, historian of ideas, social theorist, and literary critic.
  Fact 2.0: Paul-Michel Foucault was born on 15 October 1926.
  Fact 2.1: Paul-Michel Foucault died on 25 June 1984.
  Fact 2.2: Paul-Michel Foucault is generally known as Michel Foucault.
  Fact 2.3: Michel Foucault was a French philosopher.
  Fact 2.4: Michel Foucault was a historian of ideas.
  Fact 2.5: Michel Foucault was a social theorist.
  Fact 2.6: Michel Foucault was a literary critic.

Retrieved items:
<item 1>
Robert Calder (writer)
Robert Lorin Calder, a Canadian writer and professor, won the Governor General's Award for English-language non-fiction in 1989 for his "Willie: The Life of W.
Somerset Maugham", a biography based on extensive archival work and interviews with surviving associates of Maugham, in particular Alan Searle.

 Unlike Ted Morgan, who had obtained permission from Maugham's executors to publish from Maugham's letters in his biography (1980), Calder was refused
permission to do so by the Royal Literary Fund and had to rely on paraphrase in referencing Maugham's unpublished correspondence.
</item 1>

<item 2>
James F. Light
James F. Light was an American literary scholar, university vice president, and provost.

 During his academic career, he helped revive the works of satirist Nathanael West, with the first book length critical study of his work, "Nathanael West: An
Interpretive Study", (Northwestern Univ.

 Press, 1961).

 He was also the leading authority on John William De Forest, the early American realist whose work he critiqued in "John William De Forest" (Twayne Pub.,
1965), and he wrote extensively on J. D. Salinger, Robert Penn Warren and others.
</item 2>

<item 3>
Ray Birdwhistell
Collaborations with others, including initially Margaret Mead and Gregory Bateson, and later, Erving Goffman and Dell Hymes had huge influence on his work.

 For example, the book he is best known for, "Kinesics and Context", "would not have appeared if it had not been envisaged by Erving Goffman" and he explicitly
stated "the paramount and sustaining influence upon my work has been that of anthropological linguistics", a tradition most directly represented at the
University of Pennsylvania by Hymes.
</item 3>

<item 4>
H. L. Mencken
Henry Louis Mencken (September 12, 1880 – January 29, 1956) was an American journalist, satirist, cultural critic and scholar of American English.

 Known as the "Sage of Baltimore", he is regarded as one of the most influential American writers and prose stylists of the first half of the twentieth century.

 He commented widely on the social scene, literature, music, prominent politicians and contemporary movements.

 His satirical reporting on the Scopes trial, which he dubbed the "Monkey Trial", also gained him attention.
</item 4>

<item 5>
Dramaturgy (sociology)
Dramaturgy is a sociological perspective commonly used in microsociological accounts of social interaction in everyday life.

 The term was first adapted into sociology from the theatre by Erving Goffman, who developed most of the related terminology and ideas in his 1959 book, "The
Presentation of Self in Everyday Life".

 Kenneth Burke, whom Goffman would later acknowledge as an influence, had earlier presented his notions of dramatism in 1945, which in turn derives from
Shakespeare.

 However, the fundamental difference between Burke's and Goffman's view is that Burke believed that life was in fact theatre, whereas Goffman viewed theatre as
a metaphor.

 If we imagine ourselves as directors observing what goes on in the theatre of everyday life, we are doing what Goffman called dramaturgical analysis, the study
of social interaction in terms of theatrical performance.
</item 5>

<item 6>
Identity Performance
In everyday interactions, the body serves as a critical site of identity performance.

 In conveying who we are to other people, we use our bodies to project information about ourselves.

 This is done through movement, clothes, speech, and facial expressions.

 What we put forward is our best effort at what we want to say about who we are.

 Yet while we intend to convey one impression, our performance is not always interpreted as we might expect.

 Through learning to make sense of others’ responses to our behavior, we can assess how well we have conveyed what we intended.

 We can then alter our performance accordingly.

 This process of performance, interpretation, and adjustment is what Erving Goffman calls impression management.

 Impression management is a part of a larger process where people seek to define a situation through their behavior.

 People seek to define social situations by using contextual cues from the environment around them.

 Social norms emerge from situational definitions, as people learn to read cues from the environment and the people present to understand what is appropriate
behavior.
</item 6>

<item 7>
Chicago: City on the Make
Chicago: City on the Make is an essay by Nelson Algren published in 1951.

 Initially greeted with scorn by critics and newspaper editors in the city of its gaze (The "Chicago Daily News" famously called it a "Case for Ra(n)t
Control"), it is now widely regarded by scholars as the definitive prose portrait of the city of Chicago, although it has never rivaled the literary status of
Carl Sandburg's 1916 poem "Chicago."

 Algren leans heavily on the imagery and themes developed by Sandburg, to whom Algren dedicated the book.

 Curiously, he also quietly leans upon a poem about New York called "The City" by Ben Maddow, from whom Algren lifted powerful images of urban life.

 Subsequent portraits of Chicago, such as Studs Terkel's 1985 "Chicago", have likewise leaned heavily upon Algren's work.
</item 7>

<item 8>
A Walk on the Wild Side
A Walk on the Wild Side is a 1956 novel by Nelson Algren, most often quoted as the source for Algren's "three rules of life": "Never play cards with a man
called Doc.

 Never eat at a place called Mom's.

 Never sleep with a woman whose troubles are worse than your own."
</item 8>

<item 9>
William H. Gass
William Howard Gass (born July 30, 1924) is an American novelist, short-story writer, essayist, critic, and former philosophy professor.

 He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book
Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.

 His 1995 novel "The Tunnel" received the American Book Award.

 His 2013 novel "Middle C" won the 2015 William Dean Howells Medal.
</item 9>

<item 10>
Erving Goffman
Erving Goffman (11 June 1922 – 19 November 1982) was a Canadian-American sociologist and writer, considered by some "the most influential American sociologist
of the twentieth century".

 In 2007 he was listed by "The Times Higher Education Guide" as the sixth most-cited author in the humanities and social sciences, behind Anthony Giddens,
Pierre Bourdieu and Michel Foucault, and ahead of Jürgen Habermas.
</item 10>

<item 11>
Goffman (disambiguation)
Erving Goffman (1922–1982) was a Canadian sociologist
</item 11>

<item 12>
George Orwell bibliography
The bibliography of George Orwell includes journalism, essays, novels and non-fiction books written by the British writer Eric Blair (1903–50), either under his
own name or, more usually, under his pen name George Orwell.

 Orwell was a prolific writer on topics related to contemporary English society and literary criticism, whom the British newsweekly "The Economist" in 2008
declared "perhaps the 20th century's best chronicler of English culture."

 His non-fiction cultural and political criticism constitutes the majority of his work, but Orwell also wrote in several genres of fictional literature.
</item 12>

<item 13>
John Updike
John Hoyer Updike (March 18, 1932 – January 27, 2009) was an American novelist, poet, short story writer, art critic, and literary critic.

 One of only three writers to win the Pulitzer Prize for Fiction more than once (the others were Booth Tarkington and William Faulkner), Updike published more
than twenty novels, more than a dozen short-story collections, as well as poetry, art and literary criticism and children's books during his career.
</item 13>

<item 14>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 14>

<item 15>
William Gibson
William Ford Gibson (born March 17, 1948) is an American-Canadian speculative fiction writer and essayist widely credited with pioneering the science fiction
subgenre known as cyberpunk.

 Beginning his writing career in the late 1970s, his early works were noir, near-future stories that explored the effects of technology, cybernetics, and
computer networks on humans—a "combination of lowlife and high tech"—and helped to create an iconography for the information age before the ubiquity of the
Internet in the 1990s.

 Gibson notably coined the term "cyberspace" in his short story "Burning Chrome" (1982) and later popularized the concept in his acclaimed debut novel
"Neuromancer" (1984).

 These early works have been credited with "renovating" science fiction literature after it had fallen largely into insignificance in the 1970s.
</item 15>

<item 16>
Roger Garis
Roger (Carroll) Garis, ((1901--) 10, 1901 – (1967--) 30, 1967 ) was an American author known as a writer for magazines and the author of "The Outboard Boys"
series of books.

 Roger also wrote several books under pseudonyms for the Stratemeyer Syndicate, as his parents did (see My Father Was Uncle Wiggily for further details).
</item 16>

<item 17>
Michel Foucault
Paul-Michel Foucault (15 October 1926 – 25 June 1984), generally known as Michel Foucault (] ), was a French philosopher, historian of ideas, social theorist,
and literary critic.
</item 17>

<item 18>
Julie Rivkin
Julie H. Rivkin (born 1952) is an American literary critic and professor of English at Connecticut College since 1982.

 She is best known for her publications on literary theory and Henry James, and has published several works on both subjects.

 Rivkin received her B.A. and PhD from Yale University and is currently the Associate Dean of Faculty at Connecticut College, a member of the Modern Language
Association, and Vice President of the Henry James Society.

 Her other specializations include American literature and gender studies (publisher of the "Henry James Review").
</item 18>

<item 19>
The Presentation of Self in Everyday Life
The Presentation of Self in Everyday Life is a 1956 sociology book by Erving Goffman, in which Goffman uses the imagery of the theatre in order to portray the
importance of human social interaction.

 Originally published in Scotland in 1956 and in the United States in 1959, it is Goffman’s first and most famous book, for which he received the American
Sociological Association’s MacIver award in 1961.
</item 19>

<item 20>
Herbert Lottman
Herbert Lottman (August 16, 1927, Brooklyn - August 27, 2014, Paris) was an American author who specialized in writing biographies on French subjects.

 An influential biographer, he published 17 biographies, 15 of which were related to French culture, commerce, or politics; including works on Albert Camus,
Colette, Gustave Flaubert, Henri Philippe Pétain, Jules Verne, and the Rothschild banking family of France.

 He wrote that, just before dying, Albert Camus was pledged to marry.

 Camus's estate tried to block his book, partly because of this controversial statement.
</item 20>
=== END ITEM id=97c51db1ca58e9d0 ===

=== ITEM id=84ad48669de15648 ===
Gold sentences and facts:
Sentence 0: The Regulatory Reform ( Fire Safety ) Order 2005 ( officially listed as The Regulatory Reform ( Fire Safety ) Order 2005 S.I. 2005 No. 1541 ) is a statutory instrument , applicable only in England and Wales . The Order places the responsibility on individuals within an organisation to carry out risk assessments to identify , manage and reduce the risk of fire . The Order was made into law on 7 June 2005 and came into force on 1 October 2006 .
  Fact 0.0: The Regulatory Reform (Fire Safety) Order 2005 is officially listed as The Regulatory Reform (Fire Safety) Order 2005 S.I. 2005 No. 1541.
  Fact 0.1: The Regulatory Reform (Fire Safety) Order 2005 is a statutory instrument.
  Fact 0.2: The Regulatory Reform (Fire Safety) Order 2005 applies only in England and Wales.
  Fact 0.3: The Regulatory Reform (Fire Safety) Order 2005 places the responsibility on individuals within an organisation to carry out risk assessments.
  Fact 0.4: The risk assessments required by the Regulatory Reform (Fire Safety) Order 2005 identify, manage and reduce the risk of fire.
  Fact 0.5: The Regulatory Reform (Fire Safety) Order 2005 was made into law on 7 June 2005.
  Fact 0.6: The Regulatory Reform (Fire Safety) Order 2005 came into force on 1 October 2006.

Retrieved items:
<item 1>
Regulatory Reform (Fire Safety) Order 2005
wikipedia.org/w/index.php?title=Regulatory_Reform_(Fire_Safety)_Order_2005&oldid=636696481 '' Categories : Fire and rescue in the United Kingdom Statutory
Instruments of the United Kingdom 2005 in British law Talk Contents About Wikipedia Add links This page was last edited on 5 December 2014 , at 01 : 52 . Text
is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 1>

<item 2>
United Kingdom corporation tax
In 2002 it introduced a separate 10 % supplementary charge on profits from oil and gas extraction businesses , and Finance Act 2005 contained measures to
accelerate when oil and gas extraction business have to pay tax . Instead of paying their tax in four equal instalments in the seventh , tenth , thirteenth and
sixteenth month after the accounting period starts , they will be required to consolidate their third and fourth payments and pay them in the thirteenth month ,
creating a cash flow advantage for the government. Finance ( No. 2 ) Act 2005 continued measures specifically relating to life assurance companies . When
originally announced ( as Finance ( No. 3 ) Bill 2005 ) Legal & General told the Stock Exchange that £ 300 m had been wiped off its value , and Aviva ( Norwich
Union ) announced that the tax changes would cost its policy holders £ 150 m . Method of charge ( edit ) Powers to collect corporation tax must be passed
annually by parliament , otherwise there is no authority to collect it . The charge for the financial year ( beginning 1 April each year ) is imposed by
successive finance acts .
</item 2>

<item 3>
Regulatory Reform (Fire Safety) Order 2005
Regulatory Reform ( Fire Safety ) Order 2005 - wikipedia Regulatory Reform ( Fire Safety ) Order 2005 Jump to : navigation , search The Regulatory Reform ( Fire
Safety ) Order 2005 ( officially listed as The Regulatory Reform ( Fire Safety ) Order 2005 S.I. 2005 No. 1541 ) is a statutory instrument , applicable only in
England and Wales . The Order places the responsibility on individuals within an organisation to carry out risk assessments to identify , manage and reduce the
risk of fire . The Order was made into law on 7 June 2005 and came into force on 1 October 2006 . Guidance for Businesses and Organisation is available in the
form of 16 Government Published documents , with general guidance , a 5 - Step Checklist and 12 documents pertaining specifically to a particular type of
business premises . It does not normally apply to domestic premises . Contents ( hide ) 1 Guides 2 See also 3 References 4 External links Guides ( edit ) The
guides available are Do you have paying guests ?
</item 3>

<item 4>
Regulatory Reform (Fire Safety) Order 2005
Fire safety risk assessment : animal premises and stables Fire safety risk assessment : means of escape for disabled people Fire safety risk assessment : open -
air events and venues Fire safety risk assessment : transport premises and facilities Fire safety risk assessment : healthcare premises Fire safety risk
assessment : residential care premises Fire safety risk assessment : theatres , cinemas and similar premises Making your premises safe from fire Fire safety
risk assessment : 5 - step checklist Fire safety risk assessment : factories and warehouses Fire safety risk assessment : large places of assembly Fire safety
risk assessment : small and medium places of assembly Fire safety risk assessment : educational premises Fire safety risk assessment : sleeping accommodation
Fire safety risk assessment : offices and shops See also ( edit ) Fire services in the United Kingdom References ( edit ) Jump up ^ The Regulatory Reform ( Fire
Safety ) Order 2005 , England & Wales Retrieved on 20 March 2014 Jump up ^ The Regulatory Reform ( Fire Safety ) Order 2005 , England & Wales Retrieved on 20
march 2014 Jump up ^ Fire safety law and guidance documents for business Retrieved on 20 march 2014 External links ( edit ) The Regulatory Reform ( Fire Safety
) Order 2005 Retrieved from `` https://en.
</item 4>

<item 5>
United Kingdom corporation tax
Finance Acts ( 1965 -- ) , HMSO . From 1998 onwards , consolidation took place , into the Income and Corporation Taxes Act 1988 , the Taxation of Chargeable
Gains Act and the Capital Allowances Act 2001 . `` Reform of corporation tax -- A consultation document '' ( PDF ) . Inland Revenue ( now HMRC ) , and HM
Treasury . August 2002 . Archived from the original ( PDF ) on 6 February 2007 . Retrieved 17 May 2007 . `` Corporation tax reform -- A consultation document ''
( PDF ) . Inland Revenue ( now HMRC ) , and HM Treasury . August 2003 . Archived from the original ( PDF ) on 12 April 2007 . Retrieved 17 May 2007 . ``
Corporation tax reform -- Technical note '' ( PDF ) . Inland Revenue ( now HMRC ) . December 2004 . Archived from the original ( PDF ) on 21 February 2007 .
Retrieved 17 May 2007 . `` Key economic events 1955 -- 1979 '' .
</item 5>

<item 6>
Stand-your-ground law
The law was introduced in response to DPP v. Padraig Nally . A person who uses such force as is permitted by section 2 in the circumstances referred to in that
section shall not be liable in tort with respect to any injury , loss or damage arising from the use of such force . The force used is only such as is
reasonable in the circumstances as he or she believes them to be -- ( i ) to protect himself or herself or another person present in the dwelling from injury ,
assault , detention or death caused by a criminal act , ( ii ) to protect his or her property or the property of another person from appropriation , destruction
or damage caused by a criminal act , or ( iii ) to prevent the commission of a crime or to effect , or assist in effecting , a lawful arrest . It does not
matter whether the person using the force had a safe and practicable opportunity to retreat from the dwelling before using the force concerned . This law does
not apply to force used against a member of An Garda Siochána ( Irish Police ) or anyone assisting them , or a person lawfully performing a function authorised
by or under any enactment .
</item 6>

<item 7>
Indian High Courts Act 1861
1994 The Prohibition of Child Marriage Act , 2006 The Scheduled Tribes and Other Traditional Forest Dwellers ( Recognition of Forest Rights ) Act , 2006 Street
Vendors Act , 2014 State Laws Anti-Superstition and Black Magic Act The Bombay Prohibition Act , 1949 Bombay Prohibition ( Gujarat Amendment ) 2009 Chhattisgarh
Food Security Act , 2012 Maharashtra Control of Organised Crime Act The Gujarat Local Authorities Laws ( Amendment ) Bill , 2009 Puducherry Prevention of
Anti-Social Activities Act State Reorganisation Andhra Pradesh Reorganisation Act , 2014 Bihar Reorganisation Act , 2000 Madhya Pradesh Reorganisation Act ,
2000 Punjab Reorganisation Act , 1966 States Reorganisation Act , 1956 Uttar Pradesh Reorganisation Act , 2000 Terrorism Unlawful Activities ( Prevention ) Act
Transport Aircraft Act Motor Vehicles Act , 1988 National Waterways Act , 2016 Inland Vessels Act Metro Railways Act , 1978 Metro Railway Act , 2002
Organisation / Body Chartered Accountants Act , 1949 Companies Act 2013 Gram Nyayalayas Act ,
</item 7>

<item 8>
National Flood Insurance Program
The CBRA enacted a set of maps depicting the John H. Chafee Coastal Barrier Resources System ( CBRS ) in which federal flood insurance is unavailable for new or
significantly improved structures . The National Flood Insurance Reform Act of 1994 codified the Community Rating System ( an incentive program that encourages
communities to exceed the minimal federal requirements for development within floodplains ) within the NFIP . The program was further amended by the Flood
Insurance Reform Act of 2004 , with the goal of reducing `` losses to properties for which repetitive flood insurance claim payments have been made . '' The
Biggert -- Waters Flood Insurance Reform Act of 2012 ( Biggert - Waters ) modified the NFIP . At the conclusion of 2011 , as Congress passed Biggert - Waters ,
the NFIP cumulative debt was over $17 billion . A core principle of Biggert - Waters was to change the NFIP premiums to match actuarial risk - based premiums
that better reflected the expected losses and real risk of flooding . These changes included removing discounts to many policies which were being sold below
actual actuarial risk targets and eliminating `` grandfathering '' of older rates .
</item 8>

<item 9>
Board of directors
Common law duties of care and skill ( edit ) Traditionally , the level of care and skill which has to be demonstrated by a director has been framed largely with
reference to the non-executive director . In Re City Equitable Fire Insurance Co ( 1925 ) Ch 407 , it was expressed in purely subjective terms , where the court
held that : `` a director need not exhibit in the performance of his duties a greater degree of skill than may reasonably be expected from a person of his
knowledge and experience . '' ( emphasis added ) However , this decision was based firmly in the older notions ( see above ) that prevailed at the time as to
the mode of corporate decision making , and effective control residing in the shareholders ; if they elected and put up with an incompetent decision maker ,
they should not have recourse to complain . However , a more modern approach has since developed , and in Dorchester Finance Co Ltd v Stebbing ( 1989 ) BCLC 498
the court held that the rule in Equitable Fire related only to skill , and not to diligence . With respect to diligence , what was required was : `` such care
as an ordinary man might be expected to take on his own behalf . ''
</item 9>

<item 10>
Central London Property Trust Ltd v High Trees House Ltd
In my opinion , the time has now come for the validity of such a promise to be recognized . The logical consequence , no doubt is that a promise to accept a
smaller sum in discharge of a larger sum , if acted upon , is binding notwithstanding the absence of consideration : and if the fusion of law and equity leads
to this result , so much the better . That aspect was not considered in Foakes v. Beer ( 1884 ) 9 App . Cas. 605 . At this time of day however , when law and
equity have been joined together for over seventy years , principles must be reconsidered in the light of their combined effect . It is to be noticed that in
the Sixth Interim Report of the Law Revision Committee , pars. 35 , 40 , it is recommended that such a promise as that to which I have referred should be
enforceable in law even though no consideration for it has been given by the promisee . It seems to me that , to the extent I have mentioned , that result has
now been achieved by the decisions of the courts .
</item 10>
=== END ITEM id=84ad48669de15648 ===
