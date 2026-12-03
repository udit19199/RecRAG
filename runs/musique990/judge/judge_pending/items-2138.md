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

=== ITEM id=c31337c5684294c4 ===
Gold sentences and facts:
Sentence 0: Rainer Ernst (born 31 December 1961 in Neustrelitz) is a former German footballer who amassed 56 caps for East Germany.
  Fact 0.0: Rainer Ernst was born on 31 December 1961.
  Fact 0.1: Rainer Ernst was born in Neustrelitz.
  Fact 0.2: Rainer Ernst is a former German footballer.
  Fact 0.3: Rainer Ernst amassed 56 caps for East Germany.
Sentence 1: Heinz-Josef Große was a 34-year-old East German (GDR) construction worker who was shot and killed on 29 March 1982 by GDR border guards on the Inner German border at Schifflersgrund, near Bad Sooden-Allendorf.
  Fact 1.0: Heinz-Josef Große was 34 years old.
  Fact 1.1: Heinz-Josef Große was an East German (GDR) construction worker.
  Fact 1.2: Heinz-Josef Große was shot and killed on 29 March 1982.
  Fact 1.3: Heinz-Josef Große was shot and killed by GDR border guards.
  Fact 1.4: Heinz-Josef Große was shot and killed on the Inner German border at Schifflersgrund.
  Fact 1.5: Schifflersgrund is near Bad Sooden-Allendorf.
Sentence 2: East German literature is the literature produced in East Germany from the time of the Soviet occupation in 1945 until the end of the communist government in 1990. The literature of this period was heavily influenced by the concepts of socialist realism and controlled by the communist government. As a result, the literature of the German Democratic Republic (East Germany) was for decades dismissed as nothing more than "Boy meet Tractor literature", but its study is now considered a legitimate field. Because of its language, the literature is more accessible to western scholars and is considered to be one of the most reliable, if not the most reliable, sources about East Germany.
  Fact 2.0: East German literature is the literature produced in East Germany.
  Fact 2.1: East German literature was produced from the time of the Soviet occupation in 1945.
  Fact 2.2: East German literature was produced until the end of the communist government in 1990.
  Fact 2.3: East German literature of this period was heavily influenced by the concepts of socialist realism.
  Fact 2.4: East German literature of this period was controlled by the communist government.
  Fact 2.5: East German literature was dismissed for decades as nothing more than "Boy meet Tractor literature".
  Fact 2.6: East German literature was dismissed as a result of its socialist realism influence and government control.
  Fact 2.7: The study of East German literature is now considered a legitimate field.
  Fact 2.8: East German literature is more accessible to western scholars because of its language.
  Fact 2.9: East German literature is considered one of the most reliable sources about East Germany.
  Fact 2.10: East German literature is possibly the most reliable source about East Germany.

Retrieved items:
<item 1>
Natalie Horler
Natalie Horler was born in Bonn, North Rhine-Westphalia, Germany to British parents who had moved to Germany in 1980. Her father, David Horler, is a jazz
musician and her mother, Christine, is a foreign languages teacher. Horler grew up with her 2 siblings. Natalie soon began singing jazz songs in her father's
studio as well as songs from Disney movies.
</item 1>

<item 2>
Liechtenstein
Liechtenstein is bordered by Switzerland to the west and south and Austria to the east and north. It is Europe's fourth-smallest country, with an area of just
over 160 square kilometres (62 square miles)  and a population of 37,877. Divided into 11 municipalities, its capital is Vaduz, and its largest municipality is
Schaan. It is also the smallest country to border two countries.Economically, Liechtenstein has one of the highest gross domestic products per person in the
world when adjusted for purchasing power parity. It was once known as a billionaire tax haven, but is no longer on any blacklists of uncooperative tax haven
countries (see taxation section).
</item 2>

<item 3>
Transportpolizei
After German reunification in 1990 the "Transportpolizei" was dissolved, with some 1200 of its personnel transferring to the (West) German "Bahnpolizei". On
April 1, 1992 the "Bahnpolizei" was taken over by the German Federal Border Guard (now called the German Federal Police).
</item 3>

<item 4>
Ivo Werner
Ivo Werner (born 19 August 1960) is a former professional tennis player originally from Czechoslovakia who competed for both his native country as well as West
Germany. Werner, who is now a tennis coach, immigrated to West Germany in 1982 and got citizenship two years later.
</item 4>

<item 5>
Switzerland
In 2012, resident foreigners made up 23.3% of the population. Most of these (64%) were from European Union or EFTA countries. Italians were the largest single
group of foreigners with 15.6% of total foreign population. They were closely followed by Germans (15.2%), immigrants from Portugal (12.7%), France (5.6%),
Serbia (5.3%), Turkey (3.8%), Spain (3.7%), and Austria (2%). Immigrants from Sri Lanka, most of them former Tamil refugees, were the largest group among people
of Asian origin (6.3%). Additionally, the figures from 2012 show that 34.7% of the permanent resident population aged 15 or over in Switzerland, i.e. 2,335,000
persons, had an immigrant background. A third of this population (853,000) held Swiss citizenship. Four fifths of persons with an immigration background were
themselves immigrants (first generation foreigners and native-born and naturalised Swiss citizens), whereas one fifth were born in Switzerland (second
generation foreigners and native-born and naturalised Swiss citizens).
</item 5>

<item 6>
Rainer Ernst
Rainer Ernst (born 31 December 1961 in Neustrelitz) is a former German footballer who amassed 56 caps for East Germany.
</item 6>

<item 7>
Tristan von Lahnstein
Tristan von Lahnstein is a fictional character of the German soap opera "Verbotene Liebe (Forbidden Love)". The character is played by actor Jens Hartwig. He
first appeared on 23 October 2009.
</item 7>

<item 8>
Literature of East Germany
East German literature is the literature produced in East Germany from the time of the Soviet occupation in 1945 until the end of the communist government in
1990. The literature of this period was heavily influenced by the concepts of socialist realism and controlled by the communist government. As a result, the
literature of the German Democratic Republic (East Germany) was for decades dismissed as nothing more than "Boy meet Tractor literature", but its study is now
considered a legitimate field. Because of its language, the literature is more accessible to western scholars and is considered to be one of the most reliable,
if not the most reliable, sources about East Germany.
</item 8>

<item 9>
Huguenots
Frederick William, Elector of Brandenburg, invited Huguenots to settle in his realms, and a number of their descendants rose to positions of prominence in
Prussia. Several prominent German military, cultural, and political figures were ethnic Huguenot, including poet Theodor Fontane, General Hermann von François,
the hero of the First World War Battle of Tannenberg, Luftwaffe General and fighter ace Adolf Galland, Luftwaffe flying ace Hans-Joachim Marseille, and famed
U-boat captain Lothar von Arnauld de la Perière. The last Prime Minister of the (East) German Democratic Republic, Lothar de Maizière, is also a descendant of a
Huguenot family, as is the German Federal Minister of the Interior, Thomas de Maizière.
</item 9>

<item 10>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 10>

<item 11>
Thuringia
In July 2013, there were 41,000 non-Germans by citizenship living in Thuringia (1.9% of the population − among the smallest proportions of any state in
Germany). Nevertheless, the number rose from 33,000 in July 2011, an increase of 24% in only two years. About 4% of the population are migrants (including
persons that already received the German citizenship). The biggest groups of foreigners by citizenship are (as of 2012): Russians (3,100), Poles (3,000),
Vietnamese (2,800), Turks (2,100) and Ukrainians (2,000). The amount of foreigners varies between regions: the college towns Erfurt, Jena, Weimar and Ilmenau
have the highest rates, whereas there are almost no migrants living in the most rural smaller municipalities.
</item 11>

<item 12>
Thuringia
Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814, and the territory was included within the Napoleonic
Confederation of the Rhine organized in 1806. The 1815 Congress of Vienna confirmed these changes and the Thuringian states' inclusion in the German
Confederation; the Kingdom of Prussia also acquired some Thuringian territory and administered it within the Province of Saxony. The Thuringian duchies which
became part of the German Empire in 1871 during the Prussian-led unification of Germany were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg,
Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, Schwarzburg-Rudolstadt and the two principalities of Reuss Elder Line and Reuss Younger Line. In 1920, after World
War I, these small states merged into one state, called Thuringia; only Saxe-Coburg voted to join Bavaria instead. Weimar became the new capital of Thuringia.
The coat of arms of this new state was simpler than they had been previously.
</item 12>

<item 13>
Rhine
The Romans kept eight legions in five bases along the Rhine. The actual number of legions present at any base or in all, depended on whether a state or threat
of war existed. Between about AD 14 and 180, the assignment of legions was as follows: for the army of Germania Inferior, two legions at Vetera (Xanten), I
Germanica and XX Valeria (Pannonian troops); two legions at oppidum Ubiorum ("town of the Ubii"), which was renamed to Colonia Agrippina, descending to Cologne,
V Alaudae, a Celtic legion recruited from Gallia Narbonensis and XXI, possibly a Galatian legion from the other side of the empire.
</item 13>

<item 14>
Arnold Schwarzenegger
Schwarzenegger became a naturalized U.S. citizen on September 17, 1983. Shortly before he gained his citizenship, he asked the Austrian authorities for the
right to keep his Austrian citizenship, as Austria does not usually allow dual citizenship. His request was granted, and he retained his Austrian citizenship.
In 2005, Peter Pilz, a member of the Austrian Parliament from the Austrian Green Party, demanded that Parliament revoke Schwarzenegger's Austrian citizenship
due to his decision not to prevent the executions of Donald Beardslee and Stanley Williams, causing damage of reputation to Austria, where the death penalty has
been abolished since 1968. This demand was based on Article 33 of the Austrian Citizenship Act that states: "A citizen, who is in the public service of a
foreign country, shall be deprived of his citizenship, if he heavily damages the reputation or the interests of the Austrian Republic." Pilz claimed that
Schwarzenegger's actions in support of the death penalty (prohibited in Austria under Protocol 13 of the European Convention on Human Rights) had indeed done
damage to Austria's reputation.
</item 14>

<item 15>
List of territorial entities where German is an official language
Country Population 2014 / 2015 Speakers Notes (native) (second) Germany 81,083,600 74,430,000 (91.8%) 5,600,000 (6.9%) Sole nationwide official language Belgium
11,245,629 73,000 (0.6%) 2,472,746 (22%) De jure nationwide co-official language (majority language only in German speaking community) Austria 8,602,112
7,999,964 (93%) 516,000 (6%) De jure sole nationwide official language Switzerland 8,256,000 5,329,393 (64.6%) 395,000 (5%) Co-official language at federal
level; de jure sole official language in 17, co-official in 4 cantons (out of 26) Luxembourg 562,958 11,000 (2%) 380,000 (67.5%) De jure nationwide co-official
language Liechtenstein 37,370 32,075 (85.8%) 5,200 (13.
</item 15>

<item 16>
Germans
By the 1860s the Kingdom of Prussia and the Austrian Empire were the two most powerful nations dominated by German-speaking elites. Both sought to expand their
influence and territory. The Austrian Empire – like the Holy Roman Empire – was a multi-ethnic state, but German-speaking people there did not have an absolute
numerical majority; the creation of the Austro-Hungarian Empire was one result of the growing nationalism of other ethnicities especially the Hungarians.
Prussia under Otto von Bismarck would ride on the coat-tails of nationalism to unite all of modern-day Germany. The German Empire ("Second Reich") was created
in 1871 following the proclamation of Wilhelm I as head of a union of German-speaking states, while disregarding millions of its non-German subjects who desired
self-determination from German rule.
</item 16>

<item 17>
Klaus Mehnert
Klaus Mehnert (October 10, 1906, Moscow, Russia – January 2, 1984, Freudenstadt, Germany) was a globetrotting German political scientist and a journalist. As a
scholar, he was a prolific author; as a journalist, he practiced in the USSR as a correspondent, in China as a publisher, and in Germany. He was a professor at
two American universities before World War II. In the late 1970s he authored several books on recent youth led political movements (youth movements) in various
Western countries.
</item 17>

<item 18>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 18>

<item 19>
List of territorial entities where German is an official language
370 32,075 (85.8%) 5,200 (13.9%) De jure sole nationwide official language Total 109,787,669 87,875,432 9,368,946 Total speakers: 97,244,378
</item 19>

<item 20>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 20>
=== END ITEM id=c31337c5684294c4 ===

=== ITEM id=745d99ade93c9b1d ===
Gold sentences and facts:
Sentence 0: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 0.0: Charles Mingus was born in Nogales, Arizona.
  Fact 0.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 0.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 0.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 0.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 0.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 0.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 0.7: Charles Mingus's ancestors included German American ancestry.
  Fact 0.8: Charles Mingus's ancestors included African American ancestry.
  Fact 0.9: Charles Mingus's ancestors included Native American ancestry.
Sentence 1: A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
  Fact 1.0: A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus.
  Fact 1.1: Despite its title, A Modern Jazz Symposium of Music and Poetry does not contain any poetry.
  Fact 1.2: 'Scenes in the City' includes narration performed by Mel Stewart.
  Fact 1.3: The narration in 'Scenes in the City' was written by actor Lonne Elder.
  Fact 1.4: Lonne Elder wrote the narration in 'Scenes in the City' with assistance from Langston Hughes.
  Fact 1.5: The composition 'Duke's Choice' re-appears, in updated form, as 'I X Love' on the 1963 album 'Mingus Mingus Mingus Mingus Mingus'.
  Fact 1.6: 'Nouroog', 'Duke's Choice' and 'Slippers' form the basis of the suite 'Open Letter to Duke'.
  Fact 1.7: 'Open Letter to Duke' is on the album 'Mingus Ah Um'.
Sentence 2: Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi (97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
  Fact 2.0: Tucson is a city and the county seat of Pima County, Arizona, United States.
  Fact 2.1: Tucson is home to the University of Arizona.
  Fact 2.2: The 2010 United States Census put Tucson's population at 520,116.
  Fact 2.3: The 2013 estimated population of the entire Tucson metropolitan statistical area was 996,544.
  Fact 2.4: The Tucson metropolitan statistical area forms part of the larger Tucson-Nogales combined statistical area (CSA).
  Fact 2.5: The Tucson-Nogales CSA had a total population of 980,263 as of the 2010 Census.
  Fact 2.6: Tucson is the second-largest populated city in Arizona behind Phoenix.
  Fact 2.7: Phoenix and Tucson both anchor the Arizona Sun Corridor.
  Fact 2.8: Tucson is located 108 miles (174 km) southeast of Phoenix.
  Fact 2.9: Tucson is located 60 mi (97 km) north of the U.S.-Mexico border.
  Fact 2.10: Tucson is the 33rd largest city in the United States.
  Fact 2.11: Tucson is the 59th largest metropolitan area in the United States.
  Fact 2.12: Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems.
  Fact 2.13: Tucson is nicknamed Optics Valley.
Sentence 3: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 3.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 3.1: The revived race was held on Saturday night under the lights.
  Fact 3.2: Phoenix is long considered a popular Indy car track.
  Fact 3.3: Phoenix has a rich history of open wheel races.
  Fact 3.4: Phoenix's open wheel history includes a spectacular crash involving Johnny Rutherford in 1980.
  Fact 3.5: Phoenix's open wheel history includes the final career victory for Indy legend Mario Andretti in 1993.

Retrieved items:
<item 1>
Jeff Altenburg
Jeff Altenburg is a professional race car driver born in the USA. He has won sixteen national championships in both amateur and professional racing.
</item 1>

<item 2>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 2>

<item 3>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 3>

<item 4>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 4>

<item 5>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 5>

<item 6>
Exhibition game
Various auto racing organizations hold exhibition events; these events usually award no championship points to participants, but they do offer prize money to
participants. The NASCAR Sprint Cup Series holds two exhibition events annually - the Sprint Unlimited, held at Daytona International Speedway at the start of
the season, and the NASCAR Sprint All-Star Race, held at Charlotte Motor Speedway midway through the season. Both events carry a hefty purse of over USD
$1,000,000. NASCAR has also held exhibition races at Suzuka Circuit and Twin Ring Motegi in Japan and Calder Park Thunderdome in Australia.
</item 6>

<item 7>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 7>

<item 8>
Indiana
Indiana  (listen) is a U.S. state in the Midwestern and Great Lakes regions of North America. Indiana is the 38th-largest by area and the 17th-most populous of
the 50 United States. Its capital and largest city is Indianapolis. Indiana was admitted to the United States as the 19th U.S. state on December 11, 1816.
Indiana borders Lake Michigan to the northwest, Michigan to the north, Ohio to the east, Kentucky to the south and southeast, and Illinois to the west.
</item 8>

<item 9>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 9>

<item 10>
A Modern Jazz Symposium of Music and Poetry
A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in
the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's
Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the
basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
</item 10>
=== END ITEM id=745d99ade93c9b1d ===

=== ITEM id=3e501cb8c11b6305 ===
Gold sentences and facts:
Sentence 0: César Gaytan (born July 15, 1993 in Guadalajara, Jalisco, Mexico) is an undefeated Mexican professional boxer in the Bantamweight division.
  Fact 0.0: César Gaytan was born on July 15, 1993 in Guadalajara, Jalisco, Mexico.
  Fact 0.1: César Gaytan is an undefeated Mexican professional boxer.
  Fact 0.2: César Gaytan boxes in the Bantamweight division.
Sentence 1: Paula Santiago (born 1969 in Guadalajara) is a Mexican mixed media artist whose works have been displayed at the Monterrey Museum of Modern Art and several galleries in Europe and North America. Most of her work stands out by being made with her own blood and hair.
  Fact 1.0: Paula Santiago was born in 1969 in Guadalajara.
  Fact 1.1: Paula Santiago is a Mexican mixed media artist.
  Fact 1.2: Paula Santiago's works have been displayed at the Monterrey Museum of Modern Art.
  Fact 1.3: Paula Santiago's works have been displayed at several galleries in Europe and North America.
  Fact 1.4: Most of Paula Santiago's work is made with her own blood and hair.
Sentence 2: John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site. However, alternative locations have also been proposed.
  Fact 2.0: John Cabot (Italian: Giovanni Caboto) lived from about 1450 to about 1500.
  Fact 2.1: John Cabot was a Venetian navigator and explorer.
  Fact 2.2: John Cabot's 1497 discovery of the coast of North America was made under the commission of Henry VII of England.
  Fact 2.3: John Cabot's 1497 discovery was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century.
  Fact 2.4: To mark the 500th anniversary of Cabot's expedition, the Canadian and British governments both elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site.
  Fact 2.5: Alternative locations for Cabot's first landing site have also been proposed.
Sentence 3: Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
  Fact 3.0: Sebastian Cabot (also spelled 'Gaboto' or 'Cabot') lived from 1474 to December 1557.
  Fact 3.1: Sebastian Cabot was an Italian explorer.
  Fact 3.2: Sebastian Cabot was likely born in the Venetian Republic.
  Fact 3.3: Sebastian Cabot was the son of Italian explorer John Cabot (Giovanni Caboto).
  Fact 3.4: Sebastian Cabot's mother was Mattea, the Venetian wife of John Cabot.

Retrieved items:
<item 1>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 1>

<item 2>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 2>

<item 3>
Sebastian Cabot (explorer)
Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of
Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
</item 3>

<item 4>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 4>

<item 5>
Northwest Passage
The first recorded attempt to discover the Northwest Passage was the east - west voyage of John Cabot in 1497, sent by Henry VII in search of a direct route to
the Orient. In 1524, Charles V sent Estêvão Gomes to find a northern Atlantic passage to the Spice Islands. An English expedition was launched in 1576 by Martin
Frobisher, who took three trips west to what is now the Canadian Arctic in order to find the passage. Frobisher Bay, which he first charted, is named after him.
</item 5>

<item 6>
César Gaytan
César Gaytan (born July 15, 1993 in Guadalajara, Jalisco, Mexico) is an undefeated Mexican professional boxer in the Bantamweight division.
</item 6>

<item 7>
Peregrine White
Peregrine White (c. November 20, 1620 -- July 20, 1704) was the first baby boy born on the Mayflower in the harbor of Massachusetts, the second baby born on the
Mayflower's historic voyage, and the first known English child born to the Pilgrims in America. His parents, William White and his pregnant wife Susanna, with
their son Resolved White and two servants, came on the Pilgrim ship Mayflower in 1620. Peregrine White was born while the Mayflower lay at anchor in the harbor
at Cape Cod. In later life he became a person of note in Plymouth Colony, active in both military and government affairs.
</item 7>

<item 8>
British Empire
The foundations of the British Empire were laid when England and Scotland were separate kingdoms. In 1496 King Henry VII of England, following the successes of
Spain and Portugal in overseas exploration, commissioned John Cabot to lead a voyage to discover a route to Asia via the North Atlantic. Cabot sailed in 1497,
five years after the European discovery of America, and although he successfully made landfall on the coast of Newfoundland (mistakenly believing, like
Christopher Columbus, that he had reached Asia), there was no attempt to found a colony. Cabot led another voyage to the Americas the following year but nothing
was heard of his ships again.
</item 8>

<item 9>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 9>

<item 10>
John Cabot
John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the
commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To
mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as
representing Cabot's first landing site. However, alternative locations have also been proposed.
</item 10>
=== END ITEM id=3e501cb8c11b6305 ===
