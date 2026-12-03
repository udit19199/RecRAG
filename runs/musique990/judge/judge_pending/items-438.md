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

=== ITEM id=156fb23d860d2a62 ===
Gold sentences and facts:
Sentence 0: The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
  Fact 0.0: The capital and seat of the provincial government of North Holland is Haarlem.
  Fact 0.1: The largest city of North Holland is Amsterdam.
  Fact 0.2: Amsterdam is the Netherlands' capital.
  Fact 0.3: The King's Commissioner of North Holland is Johan Remkes.
  Fact 0.4: Johan Remkes has served as King's Commissioner of North Holland since 2010.
  Fact 0.5: North Holland has 51 municipalities.
  Fact 0.6: North Holland has three (including parts of) water boards.
Sentence 1: Schermer is a former municipality in the Netherlands, in the province of North Holland. The name came from ""skir mere"", which means "bright lake" (ref. Groenedijk, 2000). Since 2015 it has been a part of Alkmaar.
  Fact 1.0: Schermer is a former municipality in the Netherlands.
  Fact 1.1: Schermer is in the province of North Holland.
  Fact 1.2: The name Schermer came from 'skir mere'.
  Fact 1.3: 'Skir mere' means 'bright lake'.
  Fact 1.4: Since 2015 Schermer has been a part of Alkmaar.

Retrieved items:
<item 1>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 1>

<item 2>
August Philipp, Duke of Schleswig-Holstein-Sonderburg-Beck
August Philipp, Duke of Schleswig-Holstein-Sonderburg-Beck (11 November 1612 – 6 May 1675) was a Danish-German prince and member of the House of Oldenburg.
After acquiring the estate of Beck in Westfalen in 1646, he took the title of Duke of Schleswig-Holstein-Sonderburg-Beck.
</item 2>

<item 3>
Philadelphia
In 1655, a Dutch military campaign led by New Netherland Director-General Peter Stuyvesant took control of the Swedish colony, ending its claim to independence,
although the Swedish and Finnish settlers continued to have their own militia, religion, and court, and to enjoy substantial autonomy under the Dutch. The
English conquered the New Netherland colony in 1664, but the situation did not really change until 1682, when the area was included in William Penn's charter
for Pennsylvania.
</item 3>

<item 4>
Minister of State
Germany: Minister of State (Staatsminister in German) is the title given to a parliamentary state secretary (a member of parliament serving as a political aide
to a cabinet minister) serving in the Foreign Office or the Chancellor's Office. Accordingly, Minister of State ranks between a Secretary of State and a Federal
Minister. It is also used as the title of cabinet ministers of certain German states. Historically, the same title was used (sometimes alternating with other
styles), notably as head of government in certain of the many constituent monarchies of pre-reunion Germany, e.g. in Hesse - Darmstadt, Hesse - Kassel (or Hesse
- Cassel), Lippe, Schaumburg - Lippe, in Hannover, Mecklenburg - Strelitz, Reuss - Schleiz - Gera and Reuss Junior Line, electorate / kingdom Saxony, Saxe -
Altenburg, Saxe - Coburg - Gotha, Saxe - Meiningen, Saxe - Weimar - Eisenach, Schwarzburg - Rudolstadt and Schwarzburg - Sondershausen.
</item 4>

<item 5>
East Prussia
Because the duchy was outside of the core Holy Roman Empire, the prince-electors of Brandenburg were able to proclaim themselves King of Prussia beginning in
1701. After the annexation of most of western Royal Prussia in the First Partition of the Polish-Lithuanian Commonwealth in 1772, eastern (ducal) Prussia was
connected by land with the rest of the Prussian state and was reorganized as a province the following year (1773). Between 1829 and 1878, the Province of East
Prussia was joined with West Prussia to form the Province of Prussia.
</item 5>

<item 6>
Wes Schulmerich
Edward Wesley Schulmerich (August 21, 1901 – June 26, 1985) was an American Major League Baseball player from the state of Oregon. A native of the state, he
played baseball and football at what is now Oregon State University where he participated in three sports. On the football team, he played three positions and
earned the nickname of Ironhorse and all-conference honors. In baseball, he was a right-handed outfielder and after leaving school started his professional
career in the minor leagues. Schulmerich then became the first player from the school to make it to the Major Leagues, playing for three teams in the early
1930s. He is a member of the Oregon State University Sports Hall of Fame and the Oregon Sports Hall of Fame.
</item 6>

<item 7>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 7>

<item 8>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 8>

<item 9>
Ober-Mörlen
Ober-Mörlen is a municipality in the Wetteraukreis, in Hesse, Germany. It is located approximately 29 kilometers north of Frankfurt am Main.
</item 9>

<item 10>
States of Germany
The debate on a new delimitation of the German territory started in 1919 as part of discussions about the new constitution. Hugo Preuss, the father of the
Weimar Constitution, drafted a plan to divide the German Reich into 14 roughly equal-sized states. His proposal was turned down due to opposition of the states
and concerns of the government. Article 18 of the constitution enabled a new delimitation of the German territory but set high hurdles: Three fifth of the votes
handed in, and at least the majority of the population are necessary to decide on the alteration of territory. In fact, until 1933 there were only four changes
in the configuration of the German states: The 7 Thuringian states were merged in 1920, whereby Coburg opted for Bavaria, Pyrmont joined Prussia in 1922, and
Waldeck did so in 1929. Any later plans to break up the dominating Prussia into smaller states failed because political circumstances were not favorable to
state reforms.
</item 10>

<item 11>
States of Germany
These states were gradually de facto abolished and reduced to provinces under the Nazi regime via the Gleichschaltung process, as the states administratively
were largely superseded by the Nazi Gau system.
</item 11>

<item 12>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 12>

<item 13>
Cormoret
Cormoret is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 13>

<item 14>
List of state leaders in 1616
Lutheran Administrator of the Prince - Bishopric (1607 -- 1634) Ottoman (Turkish) Empire -- Ahmed I, Ottoman Sultan (1603 -- 1617) Poland - Sigismund III Vasa,
King of Poland (1587 -- 1632) Russia - Michael I, Tsar of Russia (1613 -- 1645) Kingdom of Scotland -- James VI (1587 -- 1625) Kingdom of Spain and Kingdom of
Portugal and the Algarves -- Philip III of Spain and II of Portugal (1598 -- 1621) Sweden - Gustavus Adolphus (1611 -- 1632) United Provinces Estates of
Friesland, Groningen, Guelders, Holland, Overijssel, Utrecht, Zeeland (1581 -- 1795) Stadtholder - Maurice of Nassau, Prince of Orange, Stadtholder of Gelre,
Holland, Overijssel, Utrecht and Zeeland (1585 -- 1625) Grand Pensionary of Holland - Johan van Oldenbarnevelt (1586 -- 1619) Republic of Venice -- Giovanni
Bembo,
</item 14>

<item 15>
New Netherland
who had been dispatched to secure the valley. Many Dutch settlers were sold into slavery in Virginia on Carr's orders, and an entire Mennonite settlement was
wiped out, led by Pieter Corneliszoon Plockhoy near modern Lewes, Delaware. The 1667 Treaty of Breda ended the Second Anglo - Dutch War; the Dutch did not press
their claims on New Netherland, and the status quo was maintained, with the Dutch occupying Suriname and the nutmeg island of Run.
</item 15>

<item 16>
Schunck's Kledingindustrie Bonaire
In 1948, Pierre Schunck (1906-1993), stemming from a family of weavers and son of the builder of the famous Glaspaleis in Heerlen, the Netherlands (see
Schunck), arrived in Bonaire to set up a clothing industry (Kledingindustrie). This clothing manufacturing would become Bonaire's first real industry, providing
employment—and health care—for a large part of the young women who were left behind when many men had left as sailors or to work for the oil companies on
Curaçao and Aruba. Preparations for the operation of this company would also result in better electricity and water supplies; eventually it would account for
half the exports of the island.
</item 16>

<item 17>
Reicholzheim
Reicholzheim is a town in Baden-Württemberg in Germany. It is located in the Tauber valley at the foothills of the Odenwald and the quiet forests of the
Spessart on the banks of the Tauber river near the mouth of the Tauber into the Main river. Reicholzheim had 1,450 inhabitants in 2003.
</item 17>

<item 18>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 18>

<item 19>
Andries de Graeff
Free Imperial Knight Andries de Graeff (19 February 1611 – 30 November 1678) was a very powerful member of the Amsterdam branch of the De Graeff - family during
the Dutch Golden Age. He became a mayor of Amsterdam and a powerful Amsterdam regent after the death of his older brother Cornelis de Graeff. Like him and their
father Jacob Dircksz de Graeff he opposed the house of Orange. In the mid-17th century he controlled the finances and politics.
</item 19>

<item 20>
Belprahon
Belprahon is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 20>

<item 21>
Ammerud
Ammerud is a part of Grorud Borough in Oslo, Norway known for its large Le Corbusier style housing blocks. The borough administration is located here.
</item 21>

<item 22>
Lordship of Frisia
When the Batavian Republic was created in 1795, the Lordship of Frisia was abolished as a relic of the Ancien Régime.
</item 22>

<item 23>
Schermer
Schermer is a former municipality in the Netherlands, in the province of North Holland. The name came from ""skir mere"", which means "bright lake" (ref.
Groenedijk, 2000). Since 2015 it has been a part of Alkmaar.
</item 23>

<item 24>
Kassel
Kassel (; spelled Cassel until 1928) is a city located on the Fulda River in northern Hesse, Germany. It is the administrative seat of the Regierungsbezirk
Kassel and the district of the same name and had 200,507 inhabitants in December 2015. The former capital of the state of Hesse-Kassel has many palaces and
parks, including the Bergpark Wilhelmshöhe, which is a UNESCO World Heritage Site. Kassel is also known for the "documenta" exhibitions of contemporary art.
Kassel has a public university with 25,000 students (2018) and a multicultural population (39% of the citizens in 2017 had a migration background).
</item 24>

<item 25>
Hammertown, Ontario
Hammertown is a community located in the township of King, in Ontario, Canada, near the intersection of the 12th concession and 17th sideroad. It was once a
small hamlet which had a general store, blacksmith shop, a schoolhouse, and a post office. People who live in Hammertown provision most of their goods and
services from Nobleton, Bolton or Schomberg.
</item 25>

<item 26>
Bergen, North Holland
Bergen () is a municipality and a town in the Netherlands, in the province of North Holland. Its North Sea beaches make it a popular destination for tourists.
In 2001, the municipality was formed from a merger of the former municipalities of Egmond, Schoorl, and the smaller community of Bergen proper that had existed
since 1811.
</item 26>

<item 27>
Isenburg-Wied
Isenburg-Wied was the name of a state of the Holy Roman Empire, based around Neuwied in modern Rhineland-Palatinate, Germany. It was renamed from
Isenburg-Braunsberg in 1388, and was superseded by Wied in 1462.
</item 27>

<item 28>
Thuringia
Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814, and the territory was included within the Napoleonic
Confederation of the Rhine organized in 1806. The 1815 Congress of Vienna confirmed these changes and the Thuringian states' inclusion in the German
Confederation; the Kingdom of Prussia also acquired some Thuringian territory and administered it within the Province of Saxony. The Thuringian duchies which
became part of the German Empire in 1871 during the Prussian-led unification of Germany were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg,
Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, Schwarzburg-Rudolstadt and the two principalities of Reuss Elder Line and Reuss Younger Line. In 1920, after World
War I, these small states merged into one state, called Thuringia; only Saxe-Coburg voted to join Bavaria instead. Weimar became the new capital of Thuringia.
The coat of arms of this new state was simpler than they had been previously.
</item 28>

<item 29>
Bob Schmitz
Robert Joseph Schmitz (September 10, 1938 – June 8, 2004) was an American football linebacker who played professionally in the National Football League for the
Pittsburgh Steelers. Schmitz graduated from New Holstein High School in New Holstein, Wisconsin. He then went on to initially attend college at University of
Wisconsin–Madison, then at Montana State University where he earned a Bachelor's degree in Business Administration.
</item 29>

<item 30>
Herbesthal railway station
Herbesthal railway station was the Prussian/German frontier station on the main railway from Germany into Belgium between 1843 and 1920. It opened to rail
traffic on 15 October 1843, and was thereby the oldest railway station frontier crossing in the world. It lost its border status on 10 January 1920, however, as
a result of changes mandated in the Treaty of Versailles, which left Herbesthal more than 10 km (6 miles) inside Belgium.
</item 30>

<item 31>
Strasbourg
Strasbourg (/ˈstræzbɜːrɡ/, French pronunciation: ​[stʁaz.buʁ, stʁas.buʁ]; Alsatian: Strossburi; German: Straßburg, [ˈʃtʁaːsbʊɐ̯k]) is the capital and largest
city of the Alsace-Champagne-Ardenne-Lorraine (ACAL) region in eastern France and is the official seat of the European Parliament. Located close to the border
with Germany, it is the capital of the Bas-Rhin département. The city and the region of Alsace were historically predominantly Alemannic-speaking, hence the
city's Germanic name. In 2013, the city proper had 275,718 inhabitants, Eurométropole de Strasbourg (Greater Strasbourg) had 475,934 inhabitants and the
Arrondissement of Strasbourg had 482,384 inhabitants.
</item 31>

<item 32>
James T. Schleifer
James Thomas Schleifer is an American historian, and emeritus Dean of the Mother Irene Gill Memorial Library, and professor at the College of New Rochelle.
</item 32>

<item 33>
Reuss-Ebersdorf
Following the death of Count Heinrich X of Reuss-Lobenstein in 1671, Reuss-Lobenstein was ruled jointly by his three sons Heinrich III, Heinrich VIII and
Heinrich X. In 1678 Reuss-Lobenstein was partitioned with Heinrich III remaining Count of Reuss-Lobenstein, Heinrich VIII becoming Count of Reuss-Hirschberg and
Heinrich X becoming the Count of Reuss-Ebersdorf.
</item 33>

<item 34>
J. William Schickel
J. William Schickel, FAIA, (1850–1907) known professionally as William Schickel, was a German-American architect and founder of the New York architectural firm
of Schickel & Ditmars.
</item 34>

<item 35>
John Shuter
John Shuter (9 February 1855 Thornton Heath, Surrey, England – 5 July 1920, Blackheath, Kent, England) was a cricketer who played for England and Surrey in the
late 19th century. He is best remembered for captaining Surrey to a string of wins in the County Championship around the time it became official in 1890, aided
by the bowler George Lohmann and back up by John Sharpe and William Lockwood. Shuter first led Surrey to the County Championship in 1887. They then came first
in 1888, tied with Lancashire and Nottinghamshire in 1889, and won again in 1890, 1891 and 1892. Shuter was a batsman and chiefly an off-side player.
</item 35>

<item 36>
Bülach District
Bülach District ("Bezirk Bülach") is one of 12 districts of the Canton of Zürich in Switzerland, with some 117,000 inhabitants the third largest in the canton.
Its administrative capital is Bülach, the largest municipality is Kloten, the location of Zurich Airport. It includes the Rafzerfeld north of the Rhine, with
Rafz, Wil, Hüntwangen and Wasterkingen.
</item 36>

<item 37>
Michel de Klerk
Michel de Klerk (24 November 1884, Amsterdam – 24 November 1923, Amsterdam) was a Dutch architect. Born to a Jewish family, he was one of the founding
architects of the movement Amsterdam School (Expressionist architecture). Early in his career he worked for other architects, including Eduard Cuypers. For a
while, he also employed the Indonesian-born Liem Bwan Tjie, who would later become his country's pioneering proponent of the Amsterdam School and modern
architecture. Of his many outstanding designs, very few have actually been built. One of his finest completed buildings is 'Het Schip' (The Ship) in the
Amsterdam district of Spaarndammerbuurt.
</item 37>

<item 38>
Lisberg
Lisberg is a community in Bavaria, Germany. It is in the Upper Franconian district of Bamberg and a member of the administrative community
("Verwaltungsgemeinschaft") of Lisberg, lying in the Steigerwald (forest).
</item 38>

<item 39>
Brendlorenzen
Brendlorenzen is a suburb of the town of Bad Neustadt an der Saale in the district of Unterfranken in Bavaria, Germany. The village is stretching along a single
main street for more than two kilometers. Its length is due to the growing together of originally two separate villages called Brend and Lorenzen. The latter
name is derived from the chapel of the same name, which is dedicated to Saint Lawrence (Lorenzo). Brend comes from the tributary of the same name, in whose
valley the place is located. Brendlorenzen has approximately 4500 residents with several new housing development sites spreading onto the surrounding farm land.
</item 39>

<item 40>
County of Ravensberg
After the War of the Jülich succession, in the Treaty of Xanten in 1614, the County of Ravensberg came to the Margraviate of Brandenburg, which became the
Kingdom of Prussia in 1701, and was administered within Minden-Ravensberg from 1719–1807, when it was dissolved during the Napoleonic Wars.
</item 40>

<item 41>
Tim Schaffer
Tim Schaffer (born January 25, 1963) is a Republican member of the Ohio Senate. He was a member of the Ohio House of Representatives from 2001 until 2006, and
of the Ohio Senate from 2007 to 2014 and also previously represented the 77th District of the Ohio House of Representatives from 2015 until 2019.
</item 41>

<item 42>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 42>

<item 43>
New Amsterdam
New Amsterdam (Dutch: Nieuw Amsterdam) was a 17th - century Dutch settlement established at the southern tip of Manhattan Island that served as the seat of the
colonial government in New Netherland. The factorij became a settlement outside Fort Amsterdam. The fort was situated on the strategic southern tip of the
island of Manhattan and was meant to defend the fur trade operations of the Dutch West India Company in the North River (Hudson River). In 1624, it became a
provincial extension of the Dutch Republic and was designated as the capital of the province in 1625.
</item 43>

<item 44>
North Holland
The capital and seat of the provincial government is Haarlem, and the province's largest city is the Netherlands' capital Amsterdam. The King's Commissioner of
North Holland is Johan Remkes, serving since 2010. There are 51 municipalities and three (including parts of) water boards in the province.
</item 44>

<item 45>
Sleen
Sleen is a village in Drenthe, Netherlands of about 2500 people. Sleen has been inhabited for centuries. Much ancient history can be found in the area,
particularly in the forests (which are planted, though). At birth and during the Republiek der Zeven Verenigde Nederlanden (Republic of the Seven United
Netherlands (1581–1795)). Sleen became the capital of one of the six “dingspels” (administrative areas) of Drenthe. When Drenthe was recognised as a province,
Sleen became a municipality capital, before it merged into the municipality of Coevorden.
</item 45>

<item 46>
Storck Barracks
Storck Barracks/Illesheim Kaserne is a United States Army facility adjacent to Illesheim, Germany, located about 15 miles northwest of Ansbach (Bavaria), about
240 miles south-southwest of Berlin.
</item 46>

<item 47>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 47>

<item 48>
Lodewijk Asscher
Asscher worked as a researcher at the University of Amsterdam from 1996 until 2002. He was elected as a Municipal councillor of Amsterdam on 8 March 2002, he
became the Parliamentary leader of the Labour Party in the Municipal council on 3 April 2004. He worked as a associate professor of Intellectual property law at
the University of Amsterdam from 1 May 2002 until 1 May 2006. Asscher was the Lijsttrekker (top candidate) for the Labour Party in the 2006 municipal election
and became Deputy Mayor and Alderman on 26 April 2006. Following the resignation of Mayor of Amsterdam Job Cohen to run for the Labour Party leadership for the
election of 2010, Asscher as Deputy Mayor served as acting Mayor of Amsterdam from 12 March 2010 until 7 July 2010. After the election of 2012 Asscher was
appointed as Deputy Prime Minister and Minister of Social Affairs and Employment in the Cabinet Rutte II, serving from 5 November 2012 until 26 October 2017.
</item 48>

<item 49>
Berdejo
Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66
inhabitants.
</item 49>

<item 50>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 50>
=== END ITEM id=156fb23d860d2a62 ===
