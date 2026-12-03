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

=== ITEM id=860ae51e8ae2a7dc ===
Gold sentences and facts:
Sentence 0: Senica District ("okres Senica") is a district in the Trnava Region of western Slovakia. The district is relatively rich in natural resources oil, gas, lignite. It is industrial district, in the late period had been established here new industrial facilities. Senica District in its present borders had been established in 1996. Administrative, cultural and economic center is its seat and largest town Senica. In Senica District is located spa Smrdáky and of cultural importance is also basilica in Šaštín.
  Fact 0.0: Senica District ("okres Senica") is a district in the Trnava Region of western Slovakia.
  Fact 0.1: Senica District is relatively rich in natural resources: oil, gas, lignite.
  Fact 0.2: Senica District is an industrial district.
  Fact 0.3: In the late period, new industrial facilities were established in Senica District.
  Fact 0.4: Senica District in its present borders was established in 1996.
  Fact 0.5: The administrative, cultural and economic center of Senica District is its seat and largest town, Senica.
  Fact 0.6: The spa Smrdáky is located in Senica District.
  Fact 0.7: The basilica in Šaštín is located in Senica District and is of cultural importance.
Sentence 1: Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a pupil in rabbinical literature of Judah Aszod.
  Fact 1.0: Heinrich Gross, also writing as Henri Gross, was born Szenicz in the Hungarian Kingdom, now Senica, Slovakia, on November 6, 1835.
  Fact 1.1: Heinrich Gross died in 1910.
  Fact 1.2: Heinrich Gross was a German rabbi.
  Fact 1.3: Heinrich Gross was a pupil in rabbinical literature of Judah Aszod.

Retrieved items:
<item 1>
Territory of the Saar Basin
The Territory of the Saar Basin (, ; ) was a region of Germany occupied and governed by the United Kingdom and France from 1920 to 1935 under a League of
Nations mandate. It had its own flag (adopted on July 28, 1920): a blue, white, and black horizontal tricolour. The blue and white stood for Bavaria, and white
and black for Prussia, out of whose lands the Saar Territory was formed. Initially, the occupation was under the auspices of the Treaty of Versailles. Its
population in 1933 was 812,000, and its capital was Saarbrücken. The territory closely corresponds with the modern German state of Saarland, but was slightly
smaller in area. After a plebiscite was held in 1935, it was returned to Germany.
</item 1>

<item 2>
List of territorial entities where German is an official language
370 32,075 (85.8%) 5,200 (13.9%) De jure sole nationwide official language Total 109,787,669 87,875,432 9,368,946 Total speakers: 97,244,378
</item 2>

<item 3>
Freystadt
Freystadt is a town in the district of Neumarkt in Bavaria, Germany. It is situated near the Rhine-Main-Danube Canal, 14 km southwest of Neumarkt in der
Oberpfalz, and 33 km southeast of Nuremberg.
</item 3>

<item 4>
Strasbourg
Strasbourg (/ˈstræzbɜːrɡ/, French pronunciation: ​[stʁaz.buʁ, stʁas.buʁ]; Alsatian: Strossburi; German: Straßburg, [ˈʃtʁaːsbʊɐ̯k]) is the capital and largest
city of the Alsace-Champagne-Ardenne-Lorraine (ACAL) region in eastern France and is the official seat of the European Parliament. Located close to the border
with Germany, it is the capital of the Bas-Rhin département. The city and the region of Alsace were historically predominantly Alemannic-speaking, hence the
city's Germanic name. In 2013, the city proper had 275,718 inhabitants, Eurométropole de Strasbourg (Greater Strasbourg) had 475,934 inhabitants and the
Arrondissement of Strasbourg had 482,384 inhabitants.
</item 4>

<item 5>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 5>

<item 6>
Switzerland
Switzerland lies between latitudes 45° and 48° N, and longitudes 5° and 11° E. It contains three basic topographical areas: the Swiss Alps to the south, the
Swiss Plateau or Central Plateau, and the Jura mountains on the west. The Alps are a high mountain range running across the central-south of the country,
comprising about 60% of the country's total area. The majority of the Swiss population live in the Swiss Plateau. Among the high valleys of the Swiss Alps many
glaciers are found, totalling an area of 1,063 square kilometres (410 sq mi). From these originate the headwaters of several major rivers, such as the Rhine,
Inn, Ticino and Rhône, which flow in the four cardinal directions into the whole of Europe. The hydrographic network includes several of the largest bodies of
freshwater in Central and Western Europe, among which are included Lake Geneva (also called le Lac Léman in French), Lake Constance (known as Bodensee in
German) and Lake Maggiore. Switzerland has more than 1500 lakes, and contains 6% of Europe's stock of fresh water.
</item 6>

<item 7>
Thuringia
During the Middle Ages, Thuringia was situated at the border between Germanic and Slavic territories, marked by the Saale river. The Ostsiedlung movement led to
the assimilation of Slavic people between the 11th and the 13th century under German rule. The population growth increased during the 18th century and stayed
high until World War I, before it slowed within the 20th century and changed to a decline since 1990. Since the beginning of Urbanisation around 1840, the
Thuringian cities have higher growth rates resp. smaller rates of decline than rural areas (many villages lost half of their population since 1950, whereas the
biggest cities (Erfurt and Jena) keep growing).
</item 7>

<item 8>
1939 German ultimatum to Lithuania
Klaipėda (German: Memel), an important seaport in East Prussia, was detached from Germany by Article 28 of the Treaty of Versailles and was governed by the
Allies according to Article 99. France assumed administration of the region while Lithuania continued to lobby for its control, claiming that it should belong
to Lithuania as it had a significant Lithuanian population (see Lithuania Minor) and was that country's only access to the Baltic Sea. Poland also laid claim to
the territory. As the Allies were hesitant to make a decision and it seemed that the region would remain a free state much like the Free City of Danzig,
Lithuania took the initiative and organized the Klaipėda Revolt in January 1923. Soviet Russia and Germany supported the action. The region, as an autonomous
territory with its own parliament (Klaipėda Parliament), was attached to Lithuania. The region covered about 2,400 km² and had a population of approximately
140,000.During the 1920s, Lithuania and Germany maintained a relatively normal relationship as they were united by anti-Polish sentiment.
</item 8>

<item 9>
Wölfersheim
Wölfersheim is a municipality in the Wetteraukreis in Hessen, Germany. It is located approximately 34 kilometers north of Frankfurt am Main.
</item 9>

<item 10>
Archangelgorod Governorate
Archangelgorod Governorate (, "Arkhangelogorodskaya guberniya"), or the Government of Archangelgorod, was an administrative division (a "guberniya") of the
Tsardom of Russia and then the Russian Empire, which existed from 1708 until 1780. Its seat was in Archangel (modern Arkhangelsk). The governorate was located
in the north of the Russian Empire and bordered Siberia Governorate in the east, Kazan Governorate in the southeast, Moscow and Ingermanland Governorates in the
southwest, Sweden (later independent Finland) in the west, and Norway in north-west. In the north, the governorate was limited by the White and Barents Seas.
</item 10>

<item 11>
Belprahon
Belprahon is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 11>

<item 12>
Hann Land District
Hann Land District is a land district (cadastral division) of Western Australia, located within the Eastern Land Division of the state. It spans roughly 24°00'S
- 25°40'S in latitude and 120°00'E - 121°40'E in longitude, east of the rabbit-proof fence. Part of the Canning Stock Route passes through the south-east of the
district. It is named in honour of explorer Frank Hann.
</item 12>

<item 13>
State of Goshen
Located in Tswana territory west of the Transvaal, Goshen existed as an independent nation for a short period; from 1882 to 1883 as the State of Goshen and,
after unification with neighbouring Stellaland, as the United States of Stellaland (Dutch: "Verenigde Staten van Stellaland") from 1883 to 1885.
</item 13>

<item 14>
Fessenheim Nuclear Power Plant
The Fessenheim Nuclear Power Plant is located in the Fessenheim commune in the Haut-Rhin department in Grand Est in north-eastern France, north east of the
Mulhouse urban area, within of the border with Germany, and approximately from Switzerland. The plant is located in the thirteenth most densely populated region
in Metropolitan France and in the centre of the European Backbone. It is the oldest operational nuclear power plant in France since the Superphénix, a fast
breeder reactor, was closed in 1996/97.
</item 14>

<item 15>
Huguenots
Frederick William, Elector of Brandenburg, invited Huguenots to settle in his realms, and a number of their descendants rose to positions of prominence in
Prussia. Several prominent German military, cultural, and political figures were ethnic Huguenot, including poet Theodor Fontane, General Hermann von François,
the hero of the First World War Battle of Tannenberg, Luftwaffe General and fighter ace Adolf Galland, Luftwaffe flying ace Hans-Joachim Marseille, and famed
U-boat captain Lothar von Arnauld de la Perière. The last Prime Minister of the (East) German Democratic Republic, Lothar de Maizière, is also a descendant of a
Huguenot family, as is the German Federal Minister of the Interior, Thomas de Maizière.
</item 15>

<item 16>
Rhine
The Romans kept eight legions in five bases along the Rhine. The actual number of legions present at any base or in all, depended on whether a state or threat
of war existed. Between about AD 14 and 180, the assignment of legions was as follows: for the army of Germania Inferior, two legions at Vetera (Xanten), I
Germanica and XX Valeria (Pannonian troops); two legions at oppidum Ubiorum ("town of the Ubii"), which was renamed to Colonia Agrippina, descending to Cologne,
V Alaudae, a Celtic legion recruited from Gallia Narbonensis and XXI, possibly a Galatian legion from the other side of the empire.
</item 16>

<item 17>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 17>

<item 18>
Altaussee
Altaussee is a municipality and spa town in the district of Liezen in Styria, Austria. The small village is nestled on the shores of the Lake Altaussee, beneath
the Loser Plateau. Occupying an area of 92 km², Altaussee is home to 1,777 people. The municipality includes two cadastral communities: Altaussee and Lupitsch.
The designated climatic spa is within the Salzkammergut region. Altaussee has the biggest salt deposits of Austria, which are still mined today.
</item 18>

<item 19>
Swedish Livonia
Swedish Livonia () was a dominion of the Swedish Empire from 1629 until 1721. The territory, which constituted the southern part of modern Estonia (including
the island of Ösel ceded by Denmark after the Treaty of Brömsebro) and the northern part of modern Latvia (the Vidzeme region), represented the conquest of the
major part of the Polish-Lithuanian Duchy of Livonia during the 1600–1629 Polish-Swedish War. Parts of Livonia and the city of Riga were under Swedish control
as early as 1621 and the situation was formalized in Truce of Altmark 1629, but the whole territory was not ceded formally until the Treaty of Oliva in 1660.
The minority part of the Wenden Voivodeship retained by the Polish–Lithuanian Commonwealth was renamed the Inflanty Voivodeship (""Livonian Principality""),
which today corresponds to the Latgale region of Latvia.
</item 19>

<item 20>
Thuringia
In July 2013, there were 41,000 non-Germans by citizenship living in Thuringia (1.9% of the population − among the smallest proportions of any state in
Germany). Nevertheless, the number rose from 33,000 in July 2011, an increase of 24% in only two years. About 4% of the population are migrants (including
persons that already received the German citizenship). The biggest groups of foreigners by citizenship are (as of 2012): Russians (3,100), Poles (3,000),
Vietnamese (2,800), Turks (2,100) and Ukrainians (2,000). The amount of foreigners varies between regions: the college towns Erfurt, Jena, Weimar and Ilmenau
have the highest rates, whereas there are almost no migrants living in the most rural smaller municipalities.
</item 20>

<item 21>
Wiehre
Wiehre (preceded in German with the definite article "die:" ""die Wiehre"") is a residential district at the edge of Freiburg im Breisgau, located southwards
and across the River Dreisam from the Old City. It is a desirable district, with comparatively quiet streets and many well-preserved commercial and residential
buildings dating from the 18th century and earlier. Housing there is expensive relative to the rest of the city. The Wiehre is bordered on the west by the
Rheintalbahn Karlsruhe-Basel, on the north by the Dreisam, on the east by the Waldsee (another district of Freiburg), and on the south by a wood known as the
Sternwald am Bromberg and the village of Günterstal (which also belongs to Freiburg). The Günterstal Landstrasse, which begins at the St. Martin's Gate in the
ancient town wall, bisects the Wiehre.
</item 21>

<item 22>
List of territorial entities where German is an official language
Country Population 2014 / 2015 Speakers Notes (native) (second) Germany 81,083,600 74,430,000 (91.8%) 5,600,000 (6.9%) Sole nationwide official language Belgium
11,245,629 73,000 (0.6%) 2,472,746 (22%) De jure nationwide co-official language (majority language only in German speaking community) Austria 8,602,112
7,999,964 (93%) 516,000 (6%) De jure sole nationwide official language Switzerland 8,256,000 5,329,393 (64.6%) 395,000 (5%) Co-official language at federal
level; de jure sole official language in 17, co-official in 4 cantons (out of 26) Luxembourg 562,958 11,000 (2%) 380,000 (67.5%) De jure nationwide co-official
language Liechtenstein 37,370 32,075 (85.8%) 5,200 (13.
</item 22>

<item 23>
Churfirsten
Churfirsten is a mountain range in the Canton of St. Gallen, Switzerland. They form the natural boundary between the canton's Toggenburg and Sarganserland
districts.
</item 23>

<item 24>
Rolf Jähnichen
Rolf Jähnichen joined the Christian Democratic Union (East Germany) in 1981. (Unlike its west German counterpart, the East German CDU, as part of the country's
National Front alliance was effectively controlled by the country's ruling SED party.) Between 1984 and 1989 Jähnichen was a member of the local council in his
hometown of , on the edge of Leipzig. Between 1989 and 1990 he was a member of the CDU party executive.
</item 24>

<item 25>
1939 German ultimatum to Lithuania
It proved to be the last territorial acquisition for Germany before World War II, producing a major downturn in Lithuania's economy and escalating pre-war
tensions for Europe as a whole.
</item 25>

<item 26>
County of Ravensberg
After the War of the Jülich succession, in the Treaty of Xanten in 1614, the County of Ravensberg came to the Margraviate of Brandenburg, which became the
Kingdom of Prussia in 1701, and was administered within Minden-Ravensberg from 1719–1807, when it was dissolved during the Napoleonic Wars.
</item 26>

<item 27>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 27>

<item 28>
Wilfried Gröbner
Wilfried Gröbner (born 18 December 1949) is a German former footballer and coach who was part of East Germany's gold medal-winning team at the 1976 Olympics.
</item 28>

<item 29>
Germany and the United Nations
Both Germanys were admitted as full members of the United Nations (UN) on 18 September 1973. The two countries eventually merged on 3 October 1990, signifying
an end of the Cold war era. Today, Germany is the third largest contributor to the UN budget, after the United States and Japan, with 190 million US dollars, or
roughly 8% of the UN budget for the 2010 - 11 biennial budget.
</item 29>

<item 30>
German military administration in occupied France during World War II
Military Administration in France Militärverwaltung in Frankreich Occupation de la France par l'Allemagne 1940 -- 1944 Flag Emblem German (pink) and Italian
(green) occupation zones of France: the zone occupée, the zone libre, the zone interdite, the Military Administration in Belgium and Northern France, and
annexed Alsace - Lorraine. Status Territory under German military administration Capital Paris Military Commander 1940 -- 1942 Otto von Stülpnagel 1942 -- 1944
Carl - Heinrich von Stülpnagel 1944 Karl Kitzinger Historical era World War II Second Compiègne armistice 22 June 1940 Case Anton 11 November 1942 Liberation of
Paris 25 August 1944 Preceded by Succeeded by French Third Republic Provisional Government of the French Republic
</item 30>

<item 31>
Brendlorenzen
Brendlorenzen is a suburb of the town of Bad Neustadt an der Saale in the district of Unterfranken in Bavaria, Germany. The village is stretching along a single
main street for more than two kilometers. Its length is due to the growing together of originally two separate villages called Brend and Lorenzen. The latter
name is derived from the chapel of the same name, which is dedicated to Saint Lawrence (Lorenzo). Brend comes from the tributary of the same name, in whose
valley the place is located. Brendlorenzen has approximately 4500 residents with several new housing development sites spreading onto the surrounding farm land.
</item 31>

<item 32>
788 Hohensteina
788 Hohensteina is a main-belt asteroid discovered on April 4, 1914, by Franz Kaiser at Heidelberg-Königstuhl State Observatory. Named for castle Hohenstein
located in the Taunus mountains.
</item 32>

<item 33>
Germans
In 1870, after France attacked Prussia, Prussia and its new allies in Southern Germany (among them Bavaria) were victorious in the Franco-Prussian War. It
created the German Empire in 1871 as a German nation-state, effectively excluding the multi-ethnic Austrian Habsburg monarchy and Liechtenstein. Integrating the
Austrians nevertheless remained a strong desire for many people of Germany and Austria, especially among the liberals, the social democrats and also the
Catholics who were a minority within the Protestant Germany.
</item 33>

<item 34>
History of Germany (1945–1990)
The Cold War divided Germany between the Allies in the west and Soviets in the east. Germans had little voice in government until 1949 when two states emerged:
</item 34>

<item 35>
Klaus Mehnert
Klaus Mehnert (October 10, 1906, Moscow, Russia – January 2, 1984, Freudenstadt, Germany) was a globetrotting German political scientist and a journalist. As a
scholar, he was a prolific author; as a journalist, he practiced in the USSR as a correspondent, in China as a publisher, and in Germany. He was a professor at
two American universities before World War II. In the late 1970s he authored several books on recent youth led political movements (youth movements) in various
Western countries.
</item 35>

<item 36>
Gerd Ludwig
Gerd Ludwig (birth name Gerhard Erich Ludwig, born March 17, 1947 in Alsfeld, Hesse, Germany) is a German-American documentary photographer and photojournalist.
</item 36>

<item 37>
Heidelberger RK
The club is one of only two professional rugby clubs in Germany, the other being SC 1880 Frankfurt. The turn to professionalism in a sport otherwise fully
amateur in Germany was made possible through the support of Hans-Peter Wild, who owns a soft drink manufacturing business.
</item 37>

<item 38>
States of Germany
These states were gradually de facto abolished and reduced to provinces under the Nazi regime via the Gleichschaltung process, as the states administratively
were largely superseded by the Nazi Gau system.
</item 38>

<item 39>
Heinrich Mann Prize
The Heinrich Mann Prize () is an essay prize that has been awarded since 1953, first by the East German Academy of Arts, then by the Academy of Arts, Berlin.
The prize, which comes with a €8,000 purse, is given annually on 27 March, Heinrich Mann's day of birth. The laureate is selected by an independent three-member
jury which usually includes the previous year's laureate.
</item 39>

<item 40>
Reichstag (North German Confederation)
The Reichstag was the Parliament of the North German Confederation (), founded after the Austro-Prussian War of 1866. It functioned until the establishment of
the German Empire in 1871. Parliamentary sessions were held in the same building as the Upper House of the Prussian Landtag, the Prussian House of Lords,
located at 3 Leipziger Straße in Berlin, Germany. The same location is now the home of the German Federal Bundesrat.
</item 40>

<item 41>
Reuss-Ebersdorf
Following the death of Count Heinrich X of Reuss-Lobenstein in 1671, Reuss-Lobenstein was ruled jointly by his three sons Heinrich III, Heinrich VIII and
Heinrich X. In 1678 Reuss-Lobenstein was partitioned with Heinrich III remaining Count of Reuss-Lobenstein, Heinrich VIII becoming Count of Reuss-Hirschberg and
Heinrich X becoming the Count of Reuss-Ebersdorf.
</item 41>

<item 42>
Maintal-Dörnigheim
Dörnigheim is the biggest district of the town of Maintal in Hesse, Germany. It is situated on the right, or northern, bank of the Main river.
</item 42>

<item 43>
Augsburg-Oberhausen
Oberhausen is one of the seventeen "Planungsräume" (English: Planning district, singular "Planungsraum") of Augsburg, Bavaria, Germany. Located in the
northwestern portion of the city, it is home to 23,510 residents as of January 1, 2006, making it one of the larger planning districts in terms of population.
Contained within Oberhausen are five "Stadtbezirke" (English: ward, singular "Stadtbezirk.") The second largest river in Augsburg, the Wertach River, flows
through Oberhausen.
</item 43>

<item 44>
Thuringia
Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814, and the territory was included within the Napoleonic
Confederation of the Rhine organized in 1806. The 1815 Congress of Vienna confirmed these changes and the Thuringian states' inclusion in the German
Confederation; the Kingdom of Prussia also acquired some Thuringian territory and administered it within the Province of Saxony. The Thuringian duchies which
became part of the German Empire in 1871 during the Prussian-led unification of Germany were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg,
Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, Schwarzburg-Rudolstadt and the two principalities of Reuss Elder Line and Reuss Younger Line. In 1920, after World
War I, these small states merged into one state, called Thuringia; only Saxe-Coburg voted to join Bavaria instead. Weimar became the new capital of Thuringia.
The coat of arms of this new state was simpler than they had been previously.
</item 44>

<item 45>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 45>

<item 46>
Heinrich Gross (rabbi)
Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a
pupil in rabbinical literature of Judah Aszod.
</item 46>

<item 47>
East Prussia
Because the duchy was outside of the core Holy Roman Empire, the prince-electors of Brandenburg were able to proclaim themselves King of Prussia beginning in
1701. After the annexation of most of western Royal Prussia in the First Partition of the Polish-Lithuanian Commonwealth in 1772, eastern (ducal) Prussia was
connected by land with the rest of the Prussian state and was reorganized as a province the following year (1773). Between 1829 and 1878, the Province of East
Prussia was joined with West Prussia to form the Province of Prussia.
</item 47>

<item 48>
Rainer Ernst
Rainer Ernst (born 31 December 1961 in Neustrelitz) is a former German footballer who amassed 56 caps for East Germany.
</item 48>

<item 49>
Reicholzheim
Reicholzheim is a town in Baden-Württemberg in Germany. It is located in the Tauber valley at the foothills of the Odenwald and the quiet forests of the
Spessart on the banks of the Tauber river near the mouth of the Tauber into the Main river. Reicholzheim had 1,450 inhabitants in 2003.
</item 49>

<item 50>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 50>

<item 51>
Switzerland
Lakes and glaciers cover about 6% of the national territory. The largest lake is Lake Geneva, in western Switzerland shared with France. The Rhône is both the
main source and outflow of Lake Geneva. Lake Constance is the second largest Swiss lake and, like the Lake Geneva, an intermediate step by the Rhine at the
border to Austria and Germany. While the Rhône flows into the Mediterranean Sea at the French Camarque region and the Rhine flows into the North Sea at
Rotterdam in the Netherlands, about 1000 km apart, both springs are only about 22 km apart from each other in the Swiss Alps.
</item 51>

<item 52>
Florstadt
Florstadt is a town in the Wetteraukreis, in Hesse, Germany. It is located approximately 26 kilometers (16 miles) northeast of Frankfurt am Main. It received
town privileges in 2007.
</item 52>

<item 53>
Teufelsbäder
The Teufelsbäder ("Devil's Baths") is the name of a moor landscape near Osterode am Harz in the Harz Mountains of central Germany. It lies within the nature
reserve of the same name southeast of Augustental on the B 243 federal road.
</item 53>

<item 54>
Hanover
Hannover 96 (nickname Die Roten or 'The Reds') is the top local football team that plays in the Bundesliga top division. Home games are played at the HDI-Arena,
which hosted matches in the 1974 and 2006 World Cups and the Euro 1988. Their reserve team Hannover 96 II plays in the fourth league. Their home games were
played in the traditional Eilenriedestadium till they moved to the HDI Arena due to DFL directives. Arminia Hannover is another very traditional soccer team in
Hanover that has played in the first league for years and plays now in the Niedersachsen-West Liga (Lower Saxony League West). Home matches are played in the
Rudolf-Kalweit-Stadium.
</item 54>

<item 55>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 55>

<item 56>
Dornbusch (Hiddensee)
The Dornbusch is a region of low rolling hills in the northern part of the German Baltic Sea island of Hiddensee. It consists mainly of ice age depositions,
that were left behind after the glacier thawed. It is one of three island cores of the Hiddensee responsible for the emergence of the lowland.
</item 56>

<item 57>
Minister of State
Germany: Minister of State (Staatsminister in German) is the title given to a parliamentary state secretary (a member of parliament serving as a political aide
to a cabinet minister) serving in the Foreign Office or the Chancellor's Office. Accordingly, Minister of State ranks between a Secretary of State and a Federal
Minister. It is also used as the title of cabinet ministers of certain German states. Historically, the same title was used (sometimes alternating with other
styles), notably as head of government in certain of the many constituent monarchies of pre-reunion Germany, e.g. in Hesse - Darmstadt, Hesse - Kassel (or Hesse
- Cassel), Lippe, Schaumburg - Lippe, in Hannover, Mecklenburg - Strelitz, Reuss - Schleiz - Gera and Reuss Junior Line, electorate / kingdom Saxony, Saxe -
Altenburg, Saxe - Coburg - Gotha, Saxe - Meiningen, Saxe - Weimar - Eisenach, Schwarzburg - Rudolstadt and Schwarzburg - Sondershausen.
</item 57>

<item 58>
Germany
Germany has a network of 227 diplomatic missions abroad and maintains relations with more than 190 countries. As of 2011, Germany is the largest contributor to
the budget of the European Union (providing 20%) and the third largest contributor to the UN (providing 8%). Germany is a member of NATO, the OECD, the G8, the
G20, the World Bank and the IMF. It has played an influential role in the European Union since its inception and has maintained a strong alliance with France
and all neighbouring countries since 1990. Germany promotes the creation of a more unified European political, economic and security apparatus.The development
policy of Germany is an independent area of foreign policy. It is formulated by the Federal Ministry for Economic Cooperation and Development and carried out by
the implementing organisations. The German government sees development policy as a joint responsibility of the international community.
</item 58>

<item 59>
Verdun
Verdun was part of the middle kingdom of Lotharingia, and in 1374 it became a free imperial city of the Holy Roman Empire. The Bishopric of Verdun formed
together with Tull (Toul) and Metz the Three Bishoprics, which were annexed by France in 1552 (recognized in 1648 by the Peace of Westphalia).
</item 59>

<item 60>
Sigmar Gabriel
Sigmar Hartmut Gabriel (born 12 September 1959) is a German politician who was Minister for Foreign Affairs from 2017 to 2018 and Vice-Chancellor of Germany
from 2013 to 2018. He was Leader of the Social Democratic Party of Germany (SPD) from 2009 to 2017, which made him the party's longest-serving leader since
Willy Brandt. He was the Federal Minister of the Environment from 2005 to 2009 and the Federal Minister for Economic Affairs and Energy from 2013 to 2017. From
1999 to 2003 Gabriel was Prime Minister of Lower Saxony.
</item 60>

<item 61>
Christian Ackermann
Christian Ackermann was born in Königsberg. He worked in Riga, Stockholm, and Gdańsk, before becoming active in Tallinn from about 1672 until his death in 1710.
In 1675, Ackermann moved to Tallinn and acquired his own workshop. He probably died either in 1710 or a short time later from plague.
</item 61>

<item 62>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 62>

<item 63>
Hörnli
Hörnli mountain is located on the territory of the community of Fischenthal, in the Zürcher Oberland, in the eastern part of canton of Zürich, in Switzerland.
It is high.
</item 63>

<item 64>
Helmut Schmidt University
The Helmut Schmidt University (), located in Hamburg, Germany, is a German military educational establishment that was founded in 1973 at the initiative of the
then-Federal Minister of Defence, Helmut Schmidt. Originally known as the "University of the Bundeswehr Hamburg" ("Universität der Bundeswehr"), its complete
official name today is "Helmut-Schmidt-Universität/Universität der Bundeswehr Hamburg". Teaching first started in Autumn of 1973. It is one of two universities
that were established by the Bundeswehr to train and educate its future and existing officers.
</item 64>

<item 65>
Ober-Mörlen
Ober-Mörlen is a municipality in the Wetteraukreis, in Hesse, Germany. It is located approximately 29 kilometers north of Frankfurt am Main.
</item 65>

<item 66>
Landesmuseum Württemberg
The museum's main location is the Old Castle in Stuttgart. The nearby granary and the cellar of the New Castle also contain parts of the collections as well as
Waldenbuch Castle outside of Stuttgart.
</item 66>

<item 67>
Heinz-Josef Große
Heinz-Josef Große was a 34-year-old East German (GDR) construction worker who was shot and killed on 29 March 1982 by GDR border guards on the Inner German
border at Schifflersgrund, near Bad Sooden-Allendorf.
</item 67>

<item 68>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 68>

<item 69>
Kaliningrad
Kaliningrad (Russian: Калининград, IPA: (kəljɪnjɪnˈɡrat); former German name: Königsberg; Yiddish: קעניגסבערג, Kenigsberg; Russian: Кёнигсберг, tr. Kyonigsberg;
Old Prussian: Twangste, Kunnegsgarbs, Knigsberg) is the administrative center of Kaliningrad Oblast, a Russian exclave between Poland and Lithuania on the
Baltic Sea.
</item 69>

<item 70>
Munich
From only 24,000 inhabitants in 1700, the city population doubled about every 30 years. It was 100,000 in 1852, 250,000 in 1883 and 500,000 in 1901. Since then,
Munich has become Germany's third largest city. In 1933, 840,901 inhabitants were counted, and in 1957 over 1 million.
</item 70>

<item 71>
German reunification
The German reunification (German: Deutsche Wiedervereinigung) was the process in 1990 in which the German Democratic Republic (GDR (German: DDR) / East Germany)
became part of the Federal Republic of Germany (FRG (German: BRD) / West Germany) to form the reunited nation of Germany, and when Berlin reunited into a single
city, as provided by its then Grundgesetz constitution Article 23. The end of the unification process is officially referred to as German unity (German:
Deutsche Einheit), celebrated on 3 October (German Unity Day) (German: Tag der deutschen Einheit). Following German reunification, Berlin was once again
designated as the capital of united Germany.
</item 71>

<item 72>
Toul
In 612, King Theudebert II of Austrasia was defeated by King Theuderic II of Burgundy near Toul. By the Treaty of Meerssen of 870, Toul became part of East
Francia, the later Holy Roman Empire. During the High Middle Ages, it became a Free Imperial City. Toul was annexed to France by King Henry II in 1552; this was
recognized by the Holy Roman Empire in the Peace of Westphalia of 1648. It then was a part of the French province of the Three Bishoprics.
</item 72>

<item 73>
Lisberg
Lisberg is a community in Bavaria, Germany. It is in the Upper Franconian district of Bamberg and a member of the administrative community
("Verwaltungsgemeinschaft") of Lisberg, lying in the Steigerwald (forest).
</item 73>

<item 74>
Intellectual property
The German equivalent was used with the founding of the North German Confederation whose constitution granted legislative power over the protection of
intellectual property (Schutz des geistigen Eigentums) to the confederation. When the administrative secretariats established by the Paris Convention (1883) and
the Berne Convention (1886) merged in 1893, they located in Berne, and also adopted the term intellectual property in their new combined title, the United
International Bureaux for the Protection of Intellectual Property.
</item 74>

<item 75>
Rural Municipality of Hanover
Hanover is a rural municipality in southeastern Manitoba, Canada, southeast of Winnipeg. It is located in Division No. 2. The city of Steinbach and town of
Niverville are adjacent to Hanover and operate as separate urban municipalities.
</item 75>

<item 76>
Hans Bornemann
Hans Bornemann (active from 1448 - d. 1474) was a late Gothic painter who was active in Hamburg. The earliest written mention of him is a record that he
received an inheritance in 1448. He was one of the founders of the Guild of Saint Luke in Hamburg. He was active in the city council of Hamburg, and painted 17
portraits of princes for the Hamburg city hall. After his death his workshop was taken over by Hinrik Funhof, who in 1475 also married Bornemann's widow.
</item 76>

<item 77>
Herbesthal railway station
Herbesthal railway station was the Prussian/German frontier station on the main railway from Germany into Belgium between 1843 and 1920. It opened to rail
traffic on 15 October 1843, and was thereby the oldest railway station frontier crossing in the world. It lost its border status on 10 January 1920, however, as
a result of changes mandated in the Treaty of Versailles, which left Herbesthal more than 10 km (6 miles) inside Belgium.
</item 77>

<item 78>
Heidelberg, Pennsylvania
Heidelberg is a borough located southwest of Pittsburgh in Allegheny County, Pennsylvania, United States. The population was 1,244 at the 2010 census. The
borough was named after Heidelberg in Germany, the native home of a large share of the early settlers.
</item 78>

<item 79>
Lindhorst railway station
Lindhorst is a railway station located in Lindhorst, Germany. The station is located on the Hannover to Minden railway. The train services are operated by
Deutsche Bahn as part of the Hanover S-Bahn. Lindhorst is served by the S1. It is in the "Region" zone of Hannover. For Information see www.gvh.de
</item 79>

<item 80>
Kassel
Kassel (; spelled Cassel until 1928) is a city located on the Fulda River in northern Hesse, Germany. It is the administrative seat of the Regierungsbezirk
Kassel and the district of the same name and had 200,507 inhabitants in December 2015. The former capital of the state of Hesse-Kassel has many palaces and
parks, including the Bergpark Wilhelmshöhe, which is a UNESCO World Heritage Site. Kassel is also known for the "documenta" exhibitions of contemporary art.
Kassel has a public university with 25,000 students (2018) and a multicultural population (39% of the citizens in 2017 had a migration background).
</item 80>

<item 81>
Liechtenstein
Liechtenstein is bordered by Switzerland to the west and south and Austria to the east and north. It is Europe's fourth-smallest country, with an area of just
over 160 square kilometres (62 square miles)  and a population of 37,877. Divided into 11 municipalities, its capital is Vaduz, and its largest municipality is
Schaan. It is also the smallest country to border two countries.Economically, Liechtenstein has one of the highest gross domestic products per person in the
world when adjusted for purchasing power parity. It was once known as a billionaire tax haven, but is no longer on any blacklists of uncooperative tax haven
countries (see taxation section).
</item 81>

<item 82>
Bernd Hüttemann
Bernd Hüttemann (born December 8, 1970 in Paderborn) is Vice President of the European Movement International and Secretary General of the European Movement
Germany.
</item 82>

<item 83>
States of Germany
The Basic Law of the Federal Republic of Germany, the federal constitution, stipulates that the structure of each Federal State's government must "conform to
the principles of republican, democratic, and social government, based on the rule of law" (Article 28). Most of the states are governed by a cabinet led by a
Ministerpräsident (Minister-President), together with a unicameral legislative body known as the Landtag (State Diet). The states are parliamentary republics
and the relationship between their legislative and executive branches mirrors that of the federal system: the legislatures are popularly elected for four or
five years (depending on the state), and the Minister-President is then chosen by a majority vote among the Landtag's members. The Minister-President appoints a
cabinet to run the state's agencies and to carry out the executive duties of the state's government.
</item 83>

<item 84>
Hans Jacob Hess
John Jacob Hess was born in Wald, Zurich, Switzerland on May 17, 1584 to Hans Heinrich Hess, a bailiff, (1534–1587) and Adelheid Kuntz (1546–1585). He had eight
older full siblings: Margaretha, Christian, Matheus, Hans, Elsy, Margaretha, Heinrich, and Dorothea; five older half-siblings from his father's first two
marriages: Adelheid, Barbara, Veronica, Catharina and Anna; and one younger half-brother, Hans, from his father's fourth marriage.
</item 84>

<item 85>
Strasbourg
With a population of 768,868 in 2012, Strasbourg's metropolitan area (only the part of the metropolitan area on French territory) is the ninth largest in France
and home to 13% of the ACAL region's inhabitants. The transnational Eurodistrict Strasbourg-Ortenau had a population of 915,000 inhabitants in 2014.
</item 85>

<item 86>
States of Germany
Federalism has a long tradition in German history. The Holy Roman Empire comprised many petty states numbering more than 300 around 1796. The number of
territories was greatly reduced during the Napoleonic Wars (1796–1814). After the Congress of Vienna (1815), 39 states formed the German Confederation. The
Confederation was dissolved after the Austro-Prussian War and replaced by a North German Federation under Prussian hegemony; this war left Prussia dominant in
Germany, and German nationalism would compel the remaining independent states to ally with Prussia in the Franco-Prussian War of 1870–71, and then to accede to
the crowning of King Wilhelm of Prussia as German Emperor. The new German Empire included 25 states (three of them, Hanseatic cities) and the imperial territory
of Alsace-Lorraine. The empire was dominated by Prussia, which controlled 65% of the territory and 62% of the population. After the territorial losses of the
Treaty of Versailles, the remaining states continued as republics of a new German federation.
</item 86>

<item 87>
Electorate of Baden
The Electorate of Baden was a State of the Holy Roman Empire from 1803 to 1806. In 1803, Napoleon bestowed the office of Prince-elector to Charles Frederick.
This only lasted until 1806, when Francis II dissolved the Empire. When the Holy Roman Empire dissolved, Baden achieved sovereignty, and Charles Frederick
became Grand Duke.
</item 87>

<item 88>
Germans
In 1866, the feud between Austria and Prussia finally came to a head. There were several reasons behind this war. As German nationalism grew strongly inside the
German Confederation and neither could decide on how Germany was going to be unified into a nation-state. The Austrians favoured the Greater Germany unification
but were not willing to give up any of the non-German-speaking land inside of the Austrian Empire and take second place to Prussia. The Prussians however wanted
to unify Germany as Little Germany primarily by the Kingdom of Prussia, whilst excluding Austria. In the final battle of the German war (Battle of Königgrätz)
the Prussians successfully defeated the Austrians and succeeded in creating the North German Confederation.
</item 88>

<item 89>
Union territory
A union territory is a type of administrative division in the Republic of India. Unlike states, which have their own elected governments, union territories are
ruled directly by the Union Government (central government), hence the name ``union territory ''. Union territories in India qualify as federal territories, by
definition.
</item 89>

<item 90>
GETEC Arena
The GETEC Arena (until 2011: ""Bördelandhalle"") is an indoor sporting arena located in Magdeburg, Germany. The maximum capacity of the arena is 8,071 people
for handball games and 8,820 for boxing matches. It is the current home to SC Magdeburg's Handball-Bundesliga team.
</item 90>

<item 91>
Carantania
In 828, Carantania finally became a margraviate of the Carolingian Empire. The local princes were deposed for following the anti-Frankish rebellion of the Lower
Pannonian prince Ljudevit Posavski and replaced by a Germanic (primarily Bavarian) ascendancy. By the 843 Treaty of Verdun, it passed into the hands of Louis
the German (804–876) who, according to the "Annales Fuldenses" (863), gave the title of a "prefect of the Carantanians" ("praelatus Carantanis") to his eldest
son Carloman. In 887 Arnulf of Carinthia (850–899), a grandson of Louis the German, assumed his title of King of the East Franks and became the first Duke of
Carinthia.
</item 91>

<item 92>
Bülach District
Bülach District ("Bezirk Bülach") is one of 12 districts of the Canton of Zürich in Switzerland, with some 117,000 inhabitants the third largest in the canton.
Its administrative capital is Bülach, the largest municipality is Kloten, the location of Zurich Airport. It includes the Rafzerfeld north of the Rhine, with
Rafz, Wil, Hüntwangen and Wasterkingen.
</item 92>

<item 93>
States of Germany
The debate on a new delimitation of the German territory started in 1919 as part of discussions about the new constitution. Hugo Preuss, the father of the
Weimar Constitution, drafted a plan to divide the German Reich into 14 roughly equal-sized states. His proposal was turned down due to opposition of the states
and concerns of the government. Article 18 of the constitution enabled a new delimitation of the German territory but set high hurdles: Three fifth of the votes
handed in, and at least the majority of the population are necessary to decide on the alteration of territory. In fact, until 1933 there were only four changes
in the configuration of the German states: The 7 Thuringian states were merged in 1920, whereby Coburg opted for Bavaria, Pyrmont joined Prussia in 1922, and
Waldeck did so in 1929. Any later plans to break up the dominating Prussia into smaller states failed because political circumstances were not favorable to
state reforms.
</item 93>

<item 94>
Storck Barracks
Storck Barracks/Illesheim Kaserne is a United States Army facility adjacent to Illesheim, Germany, located about 15 miles northwest of Ansbach (Bavaria), about
240 miles south-southwest of Berlin.
</item 94>

<item 95>
History of Germany (1945–1990)
The intended governing body of Germany was called the Allied Control Council. The commanders - in - chief exercised supreme authority in their respective zones
and acted in concert on questions affecting the whole country. Berlin, which lay in the Soviet (eastern) sector, was also divided into four sectors with the
Western sectors later becoming West Berlin and the Soviet sector becoming East Berlin, capital of East Germany.
</item 95>

<item 96>
Germans
By the 1860s the Kingdom of Prussia and the Austrian Empire were the two most powerful nations dominated by German-speaking elites. Both sought to expand their
influence and territory. The Austrian Empire – like the Holy Roman Empire – was a multi-ethnic state, but German-speaking people there did not have an absolute
numerical majority; the creation of the Austro-Hungarian Empire was one result of the growing nationalism of other ethnicities especially the Hungarians.
Prussia under Otto von Bismarck would ride on the coat-tails of nationalism to unite all of modern-day Germany. The German Empire ("Second Reich") was created
in 1871 following the proclamation of Wilhelm I as head of a union of German-speaking states, while disregarding millions of its non-German subjects who desired
self-determination from German rule.
</item 96>

<item 97>
Friedrich Christian, Margrave of Meissen
Albert Leopold Friedrich Christian Sylvester Anno Macarius, Prince of Saxony, Duke of Saxony, Margrave of Meissen (31 December 1893 – 9 August 1968) was the
second son of Frederick Augustus III, the last reigning king of Saxony before the abolition of the monarchy in 1918. Upon his father's death in 1932, he became
the head of the Royal House of Saxony. He was Captain à la suite in the Royal Bulgarian Infantry, and Grand Master of the Order of the Rue Crown, and also a
Knight in the Order of the Black Eagle and Knight Grand Cross in the Sovereign Military Order of Malta. As head of the House of Wettin after 1932, he styled
himself as "Friedrich Christian, Margrave of Meissen".
</item 97>

<item 98>
Moritz Geiger
Moritz Geiger (Frankfurt, 26 June 1880 – Seal Harbor, Maine, 9 September 1937) was a German philosopher and a disciple of Edmund Husserl. He was a member of the
Munich phenomenological school. Beside phenomenology, he dedicated himself to psychology, epistemology and aesthetics.
</item 98>

<item 99>
Heinrich Lossow
Heinrich Lossow's father was Arnold Hermann Lossow, a Bremen sculptor. His father moved to Munich in 1820 to study under Ernst Mayer. In Munich, Arnold Hermann
Lossow married and had three children: Carl Lossow in 1835, Friedrich Lossow in 1837, and Heinrich Lossow in 1843. The three boys had an affinity for art; Carl
became a historical painter, while Friedrich became a wildlife painter. Heinrich would outlive all of his siblings.
</item 99>

<item 100>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 100>
=== END ITEM id=860ae51e8ae2a7dc ===
