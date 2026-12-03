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

=== ITEM id=7fe4c29a0d06eab3 ===
Gold sentences and facts:
Sentence 0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 0.0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the 'Carolingian Renaissance'.
  Fact 0.1: Literacy increased during the Carolingian Renaissance.
  Fact 0.2: Development in the arts increased during the Carolingian Renaissance.
  Fact 0.3: Development in architecture increased during the Carolingian Renaissance.
  Fact 0.4: Development in jurisprudence increased during the Carolingian Renaissance.
  Fact 0.5: Development in liturgical and scriptural studies increased during the Carolingian Renaissance.
  Fact 0.6: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 0.7: Alcuin brought the education available in the monasteries of Northumbria to Aachen.
  Fact 0.8: Charlemagne's chancery, or writing office, made use of a new script today known as Carolingian minuscule.
  Fact 0.9: Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 0.10: Charlemagne sponsored changes in church liturgy.
  Fact 0.11: Charlemagne imposed the Roman form of church service on his domains.
  Fact 0.12: Charlemagne sponsored the use of Gregorian chant in liturgical music for the churches.
  Fact 0.13: An important activity for scholars in this period was the copying, correcting, and dissemination of basic works on religious and secular topics.
  Fact 0.14: The copying, correcting, and dissemination of basic works had the aim of encouraging learning.
  Fact 0.15: New works on religious topics were produced in this period.
  Fact 0.16: Schoolbooks were also produced in this period.
  Fact 0.17: Grammarians of the period modified the Latin language.
  Fact 0.18: Grammarians changed Latin from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government.
  Fact 0.19: By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
Sentence 1: Jean Mathonet (6 October 1925, Bévercé, Malmedy – 22 October 2004, Malmedy) was a Belgian football player who finished top scorer of the Belgian First Division with 26 goals in 1956 while playing for Standard Liège. He played 13 times with the Belgian national team between 1952 and 1958. Mathonet made his international debut on Christmas 1952 in a 0–1 friendly win against France.
  Fact 1.0: Jean Mathonet was born on 6 October 1925 in Bévercé, Malmedy.
  Fact 1.1: Jean Mathonet died on 22 October 2004 in Malmedy.
  Fact 1.2: Jean Mathonet was a Belgian football player.
  Fact 1.3: Jean Mathonet finished as top scorer of the Belgian First Division with 26 goals in 1956.
  Fact 1.4: Jean Mathonet was playing for Standard Liège when he finished as top scorer.
  Fact 1.5: Jean Mathonet played 13 times with the Belgian national team between 1952 and 1958.
  Fact 1.6: Mathonet made his international debut on Christmas 1952.
  Fact 1.7: Mathonet's international debut was a 0–1 friendly win against France.
Sentence 2: The Carnival of Malmedy is locally called Cwarmê. Even if Malmedy is located in the east Belgium, near the German-speaking area, the Cwarmê is a pure walloon and Latin carnival. The celebration takes place during 4 days before the Shrove Tuesday. The Cwarmê Sunday is the most important and insteresting to see. All the old traditional costumes parade in the street. The Cwarmê is a "street carnival" and is not only a parade. People who are disguised pass through the crowd and perform a part of the traditional costume they wear. The famous traditional costumes at the Cwarmê of Malmedy are the Haguète, the Longuès-Brèsses and the Long-Né.
  Fact 2.0: The Carnival of Malmedy is locally called Cwarmê.
  Fact 2.1: Malmedy is located in east Belgium, near the German-speaking area.
  Fact 2.2: The Cwarmê is a pure Walloon and Latin carnival.
  Fact 2.3: The celebration takes place during 4 days before Shrove Tuesday.
  Fact 2.4: The Cwarmê Sunday is the most important and interesting day to see.
  Fact 2.5: All the old traditional costumes parade in the street on Cwarmê Sunday.
  Fact 2.6: The Cwarmê is a 'street carnival'.
  Fact 2.7: The Cwarmê is not only a parade.
  Fact 2.8: People who are disguised pass through the crowd.
  Fact 2.9: Disguised people perform a part of the traditional costume they wear.
  Fact 2.10: The famous traditional costumes at the Cwarmê of Malmedy are the Haguète, the Longuès-Brèsses, and the Long-Né.
Sentence 3: Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to Hildegard.
  Fact 3.0: Rotrude (also sometimes referred to as Hruodrud/Hruodhaid) was born in 775 or 778.
  Fact 3.1: Rotrude died on 6 June 810.
  Fact 3.2: Rotrude was a Frankish princess.
  Fact 3.3: Rotrude was the second daughter of Charlemagne.
  Fact 3.4: Rotrude was the daughter of Charlemagne from his marriage to Hildegard.

Retrieved items:
<item 1>
Culture
Matthew Arnold contrasted "culture" with anarchy; other Europeans, following philosophers Thomas Hobbes and Jean-Jacques Rousseau, contrasted "culture" with
"the state of nature". According to Hobbes and Rousseau, the Native Americans who were being conquered by Europeans from the 16th centuries on were living in a
state of nature; this opposition was expressed through the contrast between "civilized" and "uncivilized." According to this way of thinking, one could classify
some countries and nations as more civilized than others and some people as more cultured than others. This contrast led to Herbert Spencer's theory of Social
Darwinism and Lewis Henry Morgan's theory of cultural evolution. Just as some critics have argued that the distinction between high and low cultures is really
an expression of the conflict between European elites and non-elites, some critics have argued that the distinction between civilized and uncivilized people is
really an expression of the conflict between European colonial powers and their colonial subjects.
</item 1>

<item 2>
Place du Colonel Fabien
The headquarters of the French Communist Party, designed by the Brazilian communist and utilitarian architect Oscar Niemeyer is located here, as is a station of
the Paris Métro. Nearby is the former location of the medieval Gibbet of Montfaucon, a multi-tiered gibbet that was for most of its history outside Paris' city
walls.
</item 2>

<item 3>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 3>

<item 4>
Rotrude
Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to
Hildegard.
</item 4>

<item 5>
Dialect
Modern Nationalism, as developed especially since the French Revolution, has made the distinction between "language" and "dialect" an issue of great political
importance. A group speaking a separate "language" is often seen as having a greater claim to being a separate "people", and thus to be more deserving of its
own independent state, while a group speaking a "dialect" tends to be seen not as "a people" in its own right, but as a sub-group, part of a bigger people,
which must content itself with regional autonomy.[citation needed] The distinction between language and dialect is thus inevitably made at least as much on a
political basis as on a linguistic one, and can lead to great political controversy, or even armed conflict.
</item 5>

<item 6>
Toul
In 612, King Theudebert II of Austrasia was defeated by King Theuderic II of Burgundy near Toul. By the Treaty of Meerssen of 870, Toul became part of East
Francia, the later Holy Roman Empire. During the High Middle Ages, it became a Free Imperial City. Toul was annexed to France by King Henry II in 1552; this was
recognized by the Holy Roman Empire in the Peace of Westphalia of 1648. It then was a part of the French province of the Three Bishoprics.
</item 6>

<item 7>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 7>

<item 8>
Paul Leo
Paul Leo was the youngest son of the Classical Philologist Friedrich Leo (1851-1914) and Cécile Leo née Hensel (1858-1928). Both parents came from families who
were assimilated German Jews, having converted to Lutheranism in the early 19th century. After the death of their father, the family lived in reduced
circumstances that were made worse by the Depression of the 1920s.
</item 8>

<item 9>
Raymond Triboulet
Raymond Triboulet (3 October 1906 – 26 May 2006) was a French politician. He was a leading World War II resistance fighter who helped U.S., Canadian, and
British troops invade France, which was then occupied by Nazi Germany.
</item 9>

<item 10>
Utrecht
The fortified city temporarily fell to the French invasion in 1672 (the Disaster Year); where the French invasion was only stopped west of Utrecht at the Old
Hollandic Waterline. In 1674, only two years after the French left, the centre of Utrecht was struck by a tornado. The halt to building before construction of
flying buttresses in the 15th century now proved to be the undoing of the central section of the cathedral of St Martin church which collapsed; creating the
current Dom square between the tower and choir. In 1713, Utrecht hosted one of the first international peace negotiations when the Treaty of Utrecht settled the
War of the Spanish Succession. Since 1723 Utrecht became the centre of the non-Roman Old Catholic Churches in the world.
</item 10>

<item 11>
Lockroy
Born in Turin as the son of Baron General Henri Simon, who forbade his son's use of his surname in an artistic career, Joseph-Philippe Simon began as an actor
under the pseudonym Lockroy at the Odéon-Théâtre de l'Europe and the Comédie-Française in Paris before devoting himself entirely to writing. For a few months in
1848 he served as provisional administrator of the Comédie-Française.
</item 11>

<item 12>
Cortébert
Cortébert is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 12>

<item 13>
Kingdom of Bohemia
After the dissolution of the Holy Roman Empire in 1806, the territory became part of the Habsburg Austrian Empire, and subsequently the Austro-Hungarian Empire
from 1867. Bohemia retained its name and formal status as a separate Kingdom of Bohemia until 1918, known as a crown land within the Austro-Hungarian Empire,
and its capital Prague was one of the empire's leading cities. The Czech language (called the Bohemian language in English usage until the 19th century) was the
main language of the Diet and the nobility until 1627 (after the Bohemian Revolt was suppressed). German was then formally made equal with Czech and eventually
prevailed as the language of the Diet until the Czech National Revival in the 19th century. German was also widely used as the language of administration in
many towns after the return of Germans immigrated and populated some areas of the country in the 13th century after the Migration Period. The royal court used
the Czech, Latin, and German languages, depending on the ruler and period.
</item 13>

<item 14>
Huguenots
A term used originally in derision, Huguenot has unclear origins. Various hypotheses have been promoted. The nickname may have been a combined reference to the
Swiss politician Besançon Hugues (died 1532) and the religiously conflicted nature of Swiss republicanism in his time, using a clever derogatory pun on the name
Hugues by way of the Dutch word Huisgenoten (literally housemates), referring to the connotations of a somewhat related word in German Eidgenosse (Confederates
as in "a citizen of one of the states of the Swiss Confederacy"). Geneva was John Calvin's adopted home and the centre of the Calvinist movement. In Geneva,
Hugues, though Catholic, was a leader of the "Confederate Party", so called because it favoured independence from the Duke of Savoy through an alliance between
the city-state of Geneva and the Swiss Confederation.
</item 14>

<item 15>
Children of the Street
Children of the Street (German: Kinder der Straße) is a 1929 German silent film directed by Carl Boese and starring Lissy Arna, Heinrich George and Rudolf
Biebrach.
</item 15>

<item 16>
Ashkenazi Jews
France's blended Jewish community is typical of the cultural recombination that is going on among Jews throughout the world. Although France expelled its
original Jewish population in the Middle Ages, by the time of the French Revolution, there were two distinct Jewish populations. One consisted of Sephardic
Jews, originally refugees from the Inquisition and concentrated in the southwest, while the other community was Ashkenazi, concentrated in formerly German
Alsace, and speaking mainly Yiddish. The two communities were so separate and different that the National Assembly emancipated them separately in 1790 and 1791.
</item 16>

<item 17>
The Imaginary Cuckold
Although Molière intended the play to be performed in one act without interruptions (as documented by La Grange in 1682), some 18th-century editors divided the
play into three acts with the breaks coming after Scenes 6 and 17. The "Imaginary Cuckold" continues to be performed today in its original one-act version both
in France and in other countries (often in translation). A performance of the play by the actors of the Comédie-Française with stage direction by Thierry
Hancisse was broadcast on France 3 television in 2002 and released on DVD in 2008.
</item 17>

<item 18>
Dutch language
In the United States, an almost extinct dialect of Dutch, Jersey Dutch, spoken by descendants of 17th-century Dutch settlers in Bergen and Passaic counties, was
still spoken as late as 1921. Other Dutch-based creole languages once spoken in the Americas include Mohawk Dutch (in Albany, New York), Berbice (in Guyana),
Skepi (in Essequibo, Guyana) and Negerhollands (in the United States Virgin Islands). Pennsylvania Dutch is not a member of the set of Dutch dialects and is
less misleadingly called Pennsylvania German.
</item 18>

<item 19>
Antoine Jacob
Antoine Jacob was the son of Zacharie Jacob, who was the first to adopt Montfleury as a stage name and had achieved great fame as an actor and playwright
himself. Both were associated with the Hôtel de Bourgogne theatre troupe, an institution supported by King Louis XIV, and Antoine was to marry Marie-Marguerite
de Soulas, daughter of the comedian Floridor in same troupe in 1665.
</item 19>

<item 20>
Czech language
Around the sixth century AD, a tribe of Slavs arrived in a portion of Central Europe. According to legend they were led by a hero named Čech, from whom the word
"Czech" derives. The ninth century brought the state of Great Moravia, whose first ruler (Rastislav of Moravia) invited Byzantine ruler Michael III to send
missionaries in an attempt to reduce the influence of East Francia on religious and political life in his country. These missionaries, Constantine and
Methodius, helped to convert the Czechs from traditional Slavic paganism to Christianity and established a church system. They also brought the Glagolitic
alphabet to the West Slavs, whose language was previously unwritten. This language, later known as Proto-Czech, was beginning to separate from its fellow West
Slavic hatchlings Proto-Slovak, Proto-Polish and Proto-Sorbian. Among other features, Proto-Czech was marked by its ephemeral use of the voiced velar fricative
consonant (/ɣ/) and consistent stress on the first syllable.
</item 20>

<item 21>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 21>

<item 22>
Thuringia
During the Middle Ages, Thuringia was situated at the border between Germanic and Slavic territories, marked by the Saale river. The Ostsiedlung movement led to
the assimilation of Slavic people between the 11th and the 13th century under German rule. The population growth increased during the 18th century and stayed
high until World War I, before it slowed within the 20th century and changed to a decline since 1990. Since the beginning of Urbanisation around 1840, the
Thuringian cities have higher growth rates resp. smaller rates of decline than rural areas (many villages lost half of their population since 1950, whereas the
biggest cities (Erfurt and Jena) keep growing).
</item 22>

<item 23>
Middle Ages
Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did
development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen
and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as
Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy,
imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for
scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning.
New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of
the Roman Empire into a more flexible form to fit the needs of the church and government.
</item 23>

<item 24>
Paris
In the late 12th-century, a school of polyphony was established at the Notre-Dame. A group of Parisian aristocrats, known as Trouvères, became known for their
poetry and songs. Troubadors were also popular. During the reign of Francois I, the lute became popular in the French court, and a national musical printing
house was established. During the Renaissance era, the French Boleroroyals "disported themselves in masques, ballets, allegorical dances, recitals, and opera
and comedy". Baroque-era composers include Jean-Baptiste Lully, Jean-Philippe Rameau, and François Couperin and were popular. The Conservatoire de Musique de
Paris was founded in 1795. By 1870, Paris had become an important centre for symphony, ballet and operatic music.
</item 24>

<item 25>
Middle Ages
By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
</item 25>

<item 26>
André Lichtenberger
André Lichtenberger (29 November 1870, Strasbourg – 23 March 1940, Paris) was a French novelist and sociologist. He held a Doctor of Letters in history. He was
the son of theologian Frédéric Auguste Lichtenberger.
</item 26>

<item 27>
Rose Bertin
Marie-Jeanne Rose Bertin (2 July 1747, Abbeville, Picardy, France – 22 September 1813, Épinay-sur-Seine) was a French milliner ("Marchandes de modes"), known as
the dressmaker to Queen Marie Antoinette. She was the first celebrated French fashion designer and is widely credited with having brought fashion and "haute
couture" to the forefront of popular culture.
</item 27>

<item 28>
Prague underground (culture)
Prague underground was an underground culture developed in Prague, Czechoslovakia in the late 1960s and 1970s during the Normalization period. The movement was
characterized by resistance against conformity, conventions, and consumerism. Because of its non-conformity, it had serious problems with the communist regime
which considered it as a political opposition.
</item 28>

<item 29>
Huguenots
Frederick William, Elector of Brandenburg, invited Huguenots to settle in his realms, and a number of their descendants rose to positions of prominence in
Prussia. Several prominent German military, cultural, and political figures were ethnic Huguenot, including poet Theodor Fontane, General Hermann von François,
the hero of the First World War Battle of Tannenberg, Luftwaffe General and fighter ace Adolf Galland, Luftwaffe flying ace Hans-Joachim Marseille, and famed
U-boat captain Lothar von Arnauld de la Perière. The last Prime Minister of the (East) German Democratic Republic, Lothar de Maizière, is also a descendant of a
Huguenot family, as is the German Federal Minister of the Interior, Thomas de Maizière.
</item 29>

<item 30>
Strasbourg
The Bibliothèque nationale et universitaire (BNU) is, with its collection of more than 3,000,000 titles, the second largest library in France after the
Bibliothèque nationale de France. It was founded by the German administration after the complete destruction of the previous municipal library in 1871 and holds
the unique status of being simultaneously a students' and a national library. The Strasbourg municipal library had been marked erroneously as "City Hall" in a
French commercial map, which had been captured and used by the German artillery to lay their guns. A librarian from Munich later pointed out "...that the
destruction of the precious collection was not the fault of a German artillery officer, who used the French map, but of the slovenly and inaccurate scholarship
of a Frenchman."
</item 30>

<item 31>
Old English
Old English is a West Germanic language, developing out of Ingvaeonic (also known as North Sea Germanic) dialects from the 5th century. It came to be spoken
over most of the territory of the Anglo-Saxon kingdoms which became the Kingdom of England. This included most of present-day England, as well as part of what
is now southeastern Scotland, which for several centuries belonged to the Anglo-Saxon kingdom of Northumbria. Other parts of the island – Wales and most of
Scotland – continued to use Celtic languages, except in the areas of Scandinavian settlements where Old Norse was spoken. Celtic speech also remained
established in certain parts of England: Medieval Cornish was spoken all over Cornwall and in adjacent parts of Devon, while Cumbric survived perhaps to the
12th century in parts of Cumbria, and Welsh may have been spoken on the English side of the Anglo-Welsh border. Norse was also widely spoken in the parts of
England which fell under Danish law.
</item 31>

<item 32>
Irish Channel, New Orleans
Irish Channel (French: "Manche irlandaise", Irish: "Cainéal na hÉireann") is a neighborhood of the city of New Orleans. A subdistrict of the Central City/Garden
District Area, its boundaries as defined by the New Orleans City Planning Commission are: Magazine Street to the north, First Street to the east, the
Mississippi River to the south and Toledano Street to the west.
</item 32>

<item 33>
Peter Altenberg
Peter Altenberg (9 March 1859 – 8 January 1919) was a writer and poet from Vienna, Austria. He was key to the genesis of early modernism in the city.
</item 33>

<item 34>
Normans
The Normans (Norman: Nourmands; French: Normands; Latin: Normanni) were the people who in the 10th and 11th centuries gave their name to Normandy, a region in
France. They were descended from Norse ("Norman" comes from "Norseman") raiders and pirates from Denmark, Iceland and Norway who, under their leader Rollo,
agreed to swear fealty to King Charles III of West Francia. Through generations of assimilation and mixing with the native Frankish and Roman-Gaulish
populations, their descendants would gradually merge with the Carolingian-based cultures of West Francia. The distinct cultural and ethnic identity of the
Normans emerged initially in the first half of the 10th century, and it continued to evolve over the succeeding centuries.
</item 34>

<item 35>
Strasbourg
Strasbourg (/ˈstræzbɜːrɡ/, French pronunciation: ​[stʁaz.buʁ, stʁas.buʁ]; Alsatian: Strossburi; German: Straßburg, [ˈʃtʁaːsbʊɐ̯k]) is the capital and largest
city of the Alsace-Champagne-Ardenne-Lorraine (ACAL) region in eastern France and is the official seat of the European Parliament. Located close to the border
with Germany, it is the capital of the Bas-Rhin département. The city and the region of Alsace were historically predominantly Alemannic-speaking, hence the
city's Germanic name. In 2013, the city proper had 275,718 inhabitants, Eurométropole de Strasbourg (Greater Strasbourg) had 475,934 inhabitants and the
Arrondissement of Strasbourg had 482,384 inhabitants.
</item 35>

<item 36>
Huguenots
Prince Louis de Condé, along with his sons Daniel and Osias,[citation needed] arranged with Count Ludwig von Nassau-Saarbrücken to establish a Huguenot
community in present-day Saarland in 1604. The Count supported mercantilism and welcomed technically skilled immigrants into his lands, regardless of their
religion. The Condés established a thriving glass-making works, which provided wealth to the principality for many years. Other founding families created
enterprises based on textiles and such traditional Huguenot occupations in France. The community and its congregation remain active to this day, with
descendants of many of the founding families still living in the region. Some members of this community emigrated to the United States in the 1890s.
</item 36>

<item 37>
Sprachgitter
Sprachgitter is a 1959 German-language poetry collection by Paul Celan, published by S. Fischer Verlag. It was translated to English by Joachim Groschel in 1971
as Speech-Grille, and as Language Mesh by Michael Hamburger in 1988.
</item 37>

<item 38>
Middle Ages
Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and
comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de
geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth
(d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von
Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the
kings of England.
</item 38>

<item 39>
Natalie Horler
Natalie Horler was born in Bonn, North Rhine-Westphalia, Germany to British parents who had moved to Germany in 1980. Her father, David Horler, is a jazz
musician and her mother, Christine, is a foreign languages teacher. Horler grew up with her 2 siblings. Natalie soon began singing jazz songs in her father's
studio as well as songs from Disney movies.
</item 39>

<item 40>
Trotta (film)
Trotta is a 1971 West German film directed by Johannes Schaaf. It is based on the 1938 novel "Die Kapuzinergruft" ("The Emperor's Tomb") by Austrian author
Joseph Roth. It was chosen as West Germany's official submission to the 45th Academy Awards for Best Foreign Language Film, but did not manage to receive a
nomination. It was also entered into the 1972 Cannes Film Festival.
</item 40>

<item 41>
Classical music
Classical music has often incorporated elements or material from popular music of the composer's time. Examples include occasional music such as Brahms' use of
student drinking songs in his Academic Festival Overture, genres exemplified by Kurt Weill's The Threepenny Opera, and the influence of jazz on early- and
mid-20th-century composers including Maurice Ravel, exemplified by the movement entitled "Blues" in his sonata for violin and piano. Certain postmodern,
minimalist and postminimalist classical composers acknowledge a debt to popular music.
</item 41>

<item 42>
Duchess Marie Antoinette of Mecklenburg
Duchess Marie Antoinette of Mecklenburg-Schwerin, also "Manette" (Marie Antoinette Margarethe Mathilde; 28 May 1884 – 26 October 1944) was the second daughter
of Duke Paul Frederick of Mecklenburg and the Austrian-born Princess Marie of Windisch-Graetz.
</item 42>

<item 43>
Heinrich Gross (rabbi)
Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a
pupil in rabbinical literature of Judah Aszod.
</item 43>

<item 44>
Peter Strudel
In 1726, however, a re-establishment took place through Jakob van Schuppen as "K.k. Hofacademie of the painters, sculptor and architecture", which still exists.
Peter Strudel is considered as a founder of the oldest art academy of central Europe, the Academy of Fine Arts Vienna. One year before the death of Strudel, the
"Strudelhof" included a plague house, where those afflicted by the epidemic were treated and quarantined.
</item 44>

<item 45>
Dutch language
Dutch dialects and regional languages are not spoken as often as they used to be. Recent research by Geert Driessen shows that the use of dialects and regional
languages among both Dutch adults and youth is in heavy decline. In 1995, 27 percent of the Dutch adult population spoke a dialect or regional language on a
regular basis, while in 2011 this was no more than 11 percent. In 1995, 12 percent of the primary school aged children spoke a dialect or regional language,
while in 2011 this had declined to 4 percent. Of the three officially recognized regional languages Limburgish is spoken most (in 2011 among adults 54%, among
children 31%) and Dutch Low Saxon least (adults 15%, children 1%); Frisian occupies a middle position (adults 44%, children 22%).
</item 45>

<item 46>
Cinderella
Cinderella (Italian: Cenerentola, French: Cendrillon, German: Aschenputtel), or The Little Glass Slipper, is a folk tale embodying a myth - element of unjust
oppression and triumphant reward. Thousands of variants are known throughout the world. The title character is a young woman living in unfortunate
circumstances, that are suddenly changed to remarkable fortune. The story of Rhodopis, recounted by the Greek geographer Strabo in around 7 BC, about a Greek
slave girl who marries the king of Egypt, is usually considered as the earliest known variant of the ``Cinderella ''story. The first literary European version
of the story was published in Italy by Giambattista Basile in his Pentamerone in 1634; the most popular version was published by Charles Perrault in Histoires
ou contes du temps passé in 1697, and later by the Brothers Grimm in their folk tale collection Grimms' Fairy Tales in 1812.
</item 46>

<item 47>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 47>

<item 48>
Claudia Cardinale
Claudia Cardinale was born Claude Joséphine Rose Cardinale in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia, on 15 April 1938. Her
mother, Yolande Greco, was born in Tunisia to Sicilian emigrants from Trapani. Her maternal grandparents had a small shipbuilding firm in Trapani, but later
settled in La Goulette, where a large Italian community existed. Her father, Francesco Cardinale, was a railway worker, born in Gela, Sicily. Her native
languages were French, Tunisian Arabic, and the Sicilian language of her parents. She did not learn to speak Italian until she had already begun to be cast for
Italian films.
</item 48>

<item 49>
Carantania
In 828, Carantania finally became a margraviate of the Carolingian Empire. The local princes were deposed for following the anti-Frankish rebellion of the Lower
Pannonian prince Ljudevit Posavski and replaced by a Germanic (primarily Bavarian) ascendancy. By the 843 Treaty of Verdun, it passed into the hands of Louis
the German (804–876) who, according to the "Annales Fuldenses" (863), gave the title of a "prefect of the Carantanians" ("praelatus Carantanis") to his eldest
son Carloman. In 887 Arnulf of Carinthia (850–899), a grandson of Louis the German, assumed his title of King of the East Franks and became the first Duke of
Carinthia.
</item 49>

<item 50>
Carnival
The Carnival of Malmedy is locally called Cwarmê. Even if Malmedy is located in the east Belgium, near the German-speaking area, the Cwarmê is a pure walloon
and Latin carnival. The celebration takes place during 4 days before the Shrove Tuesday. The Cwarmê Sunday is the most important and insteresting to see. All
the old traditional costumes parade in the street. The Cwarmê is a "street carnival" and is not only a parade. People who are disguised pass through the crowd
and perform a part of the traditional costume they wear. The famous traditional costumes at the Cwarmê of Malmedy are the Haguète, the Longuès-Brèsses and the
Long-Né.
</item 50>

<item 51>
Ciboulette
Ciboulette is a French opérette in three acts, music by Reynaldo Hahn, libretto by Robert de Flers and Francis de Croisset, first performed at the Théâtre des
Variétés, in Paris, on 7 April 1923. One of the most elegant and refined composition of Hahn, considered as one of the last masterpieces of French operetta.
</item 51>

<item 52>
Reinhold Conrad Muschler
Reinhold Conrad Muschler aka Reno Muschler (9 August 1882 Berlin – 10 December 1957 Berlin), was a German botanist, explorer and writer, who worked on the
taxonomy of North African flora. He travelled extensively with Ernest Friedrich Gilg (1867–1933) and carried out a revision of the flora of Patagonia. His
parents were both well-known singers at the Court Opera in Berlin.
</item 52>

<item 53>
Jean Lambert-Rucki
Born in 1888 in Kraków, Poland, Jean Lambert-Rucki was the youngest of a large family. He was eleven years old when his father died suddenly. A child prodigy,
he earned a living by making portraits that surprised the Bourgeoisie of Kraków.
</item 53>

<item 54>
André Jolivet
André Jolivet (, 8 August 1905 – 20 December 1974) was a French composer. Known for his devotion to French culture and musical thought, Jolivet drew on his
interest in acoustics and atonality, as well as both ancient and modern musical influences, particularly on instruments used in ancient times. He composed in a
wide variety of forms for many different types of ensembles.
</item 54>

<item 55>
Mart Stam
His style of design has been classified as New Objectivity, an art movement formed during the depression in 1920's Germany, as a counter-movement and an out
growth of Expressionism.
</item 55>

<item 56>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 56>

<item 57>
Culture
In the humanities, one sense of culture, as an attribute of the individual, has been the degree to which they have cultivated a particular level of
sophistication, in the arts, sciences, education, or manners. The level of cultural sophistication has also sometimes been seen to distinguish civilizations
from less complex societies. Such hierarchical perspectives on culture are also found in class-based distinctions between a high culture of the social elite and
a low culture, popular culture or folk culture of the lower classes, distinguished by the stratified access to cultural capital. In common parlance, culture is
often used to refer specifically to the symbolic markers used by ethnic groups to distinguish themselves visibly from each other such as body modification,
clothing or jewelry.[dubious – discuss] Mass culture refers to the mass-produced and mass mediated forms of consumer culture that emerged in the 20th century.
Some schools of philosophy, such as Marxism and critical theory, have argued that culture is often used politically as a tool of the elites to manipulate the
lower classes and create a false consciousness, such perspectives common in the discipline of cultural studies.
</item 57>

<item 58>
Roger Carel
Roger Carel (born Roger Bancharel; 14 August 1927) is a French actor and voice talent, known for his recurring film roles as Asterix, the French voice of "Star
Wars'" C-3PO, and the French voice of Winnie-the-Pooh, Piglet, and Rabbit in Winnie the Pooh. He is also dubbing David Suchet as Hercule Poirot in Agatha
Christie's Poirot. He also voiced Wally Gator, Mickey Mouse, Yogi Bear, Kermit the Frog, Heathcliff, Foghorn Leghorn, ALF and many other famous characters in
French. He was born in Paris, France.
</item 58>

<item 59>
Frédéric Chopin
At the funeral of the tenor Adolphe Nourrit in Paris in 1839, Chopin made a rare appearance at the organ, playing a transcription of Franz Schubert's lied Die
Gestirne. On 26 July 1840 Chopin and Sand were present at the dress rehearsal of Berlioz's Grande symphonie funèbre et triomphale, composed to commemorate the
tenth anniversary of the July Revolution. Chopin was reportedly unimpressed with the composition.
</item 59>

<item 60>
Vincent Voiture
Vincent Voiture (24 February 1597 – 26 May 1648), French poet and writer of prose, was the son of a rich wine merchant of Amiens. He was introduced by a
schoolfellow, the count Claude d'Avaux, to Gaston, Duke of Orléans, and accompanied him to Brussels and Lorraine on diplomatic missions.
</item 60>

<item 61>
Carnival
Some Belgian cities hold Carnivals during Lent. One of the best-known is Stavelot, where the Carnival de la Laetare takes place on Laetare Sunday, the fourth
Sunday of Lent. The participants include the Blancs-Moussis, who dress in white, carry long red noses and parade through town attacking bystanders with confetti
and dried pig bladders. The town of Halle also celebrates on Laetare Sunday. Belgium's oldest parade is the Carnival Parade of Maaseik, also held on Laetare
Sunday, which originated in 1865.
</item 61>

<item 62>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 62>

<item 63>
Carnival
In Argentina, the most representative Carnival performed is the so-called Murga, although other famous Carnivals, more like Brazil's, are held in Argentine
Mesopotamia and the North-East. Gualeguaychú in the east of Entre Ríos province is the most important Carnival city and has one of the largest parades. It
adopts a musical background similar to Brazilian or Uruguayan Carnival. Corrientes is another city with a Carnival tradition. Chamame is a popular musical
style. In all major cities and many towns throughout the country, Carnival is celebrated.
</item 63>

<item 64>
Germans
By the Middle Ages, large numbers of Jews lived in the Holy Roman Empire and had assimilated into German culture, including many Jews who had previously
assimilated into French culture and had spoken a mixed Judeo-French language. Upon assimilating into German culture, the Jewish German peoples incorporated
major parts of the German language and elements of other European languages into a mixed language known as Yiddish. However tolerance and assimilation of Jews
in German society suddenly ended during the Crusades with many Jews being forcefully expelled from Germany and Western Yiddish disappeared as a language in
Germany over the centuries, with German Jewish people fully adopting the German language.
</item 64>

<item 65>
Dutch language
Until roughly the 16th century, speakers of all the varieties of the West Germanic languages from the mouth of the Rhine to the Alps had been accustomed to
refer to their native speech as Dietsch, (Neder)duyts or some other cognate of theudisk. This let inevitably to confusion since similar terms referred to
different languages. Therefore, in the 16th century, a differentiation took place. Owing to Dutch commercial and colonial rivalry in the 16th and 17th
centuries, the English term came to refer exclusively to the Dutch. A notable exception is Pennsylvania Dutch, which is a West Central German variety called
Deitsch by its speakers. Jersey Dutch, on the other hand, as spoken until the 1950s in New Jersey, is a Dutch-based creole.
</item 65>

<item 66>
Cormoret
Cormoret is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 66>

<item 67>
Fol-de-Rol
Fol-de-Rol is a prime-time family variety special in the USA that was set at a medieval fair, produced by Sid and Marty Krofft and based on their 1968 live
puppet show. It was broadcast by ABC on February 27, 1972. It was directed by Tony Charmoli and scripted by David Robison, Les Pine, Jerry Mayer and Dennis
Kleinhole.
</item 67>

<item 68>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 68>

<item 69>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 69>

<item 70>
Dialect
The situation in Switzerland and Liechtenstein is different from the rest of the German-speaking countries. The Swiss German dialects are the default everyday
language in virtually every situation, whereas standard German is seldom spoken. Some Swiss German speakers perceive standard German to be a foreign language.
</item 70>

<item 71>
Rhine
The Rhine is the longest river in Germany. It is here that the Rhine encounters some more of its main tributaries, such as the Neckar, the Main and, later, the
Moselle, which contributes an average discharge of more than 300 m3/s (11,000 cu ft/s). Northeastern France drains to the Rhine via the Moselle; smaller rivers
drain the Vosges and Jura Mountains uplands. Most of Luxembourg and a very small part of Belgium also drain to the Rhine via the Moselle. As it approaches the
Dutch border, the Rhine has an annual mean discharge of 2,290 m3/s (81,000 cu ft/s) and an average width of 400 m (1,300 ft).
</item 71>

<item 72>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 72>

<item 73>
Prince Jean of Luxembourg
Prince Jean of Luxembourg (given names: "Jean Félix Marie Guillaume"; born 15 May 1957 at Betzdorf Castle), the second son of Jean, Grand Duke of Luxembourg and
Princess Joséphine-Charlotte of Belgium. He is the twin brother of Princess Margaretha. He frequently goes by the name of Jean Nassau.
</item 73>

<item 74>
Cardillac
Cardillac is an opera by Paul Hindemith in three acts and four scenes. Ferdinand Lion wrote the libretto based on characters from the short story "Das Fräulein
von Scuderi" by E.T.A. Hoffmann.
</item 74>

<item 75>
The Miracle Child
The Miracle Child (French: L'enfant du miracle) is a 1932 French science fiction film based on a play of the same name by Robert Charvay and Paul Gavault. The
plot of the film centers around a widow named Blanche Montel who endeavours to find a man with whom to produce a child so that she can pretend that the child
was her late husband's and so inherit a fortune. In a scene which has been cited as particularly humorous, a few characters interrupt a Spiritualist séance and
are subsequently believed to be ghosts. Ginette Leclerc's minor role in "The Miracle Child" was one of her first acting roles in a long and successful career.
</item 75>

<item 76>
Huguenots
One of the most prominent Huguenot refugees in the Netherlands was Pierre Bayle. He started teaching in Rotterdam, where he finished writing and publishing his
multi-volume masterpiece, Historical and Critical Dictionary. It became one of the 100 foundational texts of the US Library of Congress. Some Huguenot
descendants in the Netherlands may be noted by French family names, although they typically use Dutch given names. Due to the Huguenots' early ties with the
leadership of the Dutch Revolt and their own participation, some of the Dutch patriciate are of part-Huguenot descent. Some Huguenot families have kept alive
various traditions, such as the celebration and feast of their patron Saint Nicolas, similar to the Dutch Sint Nicolaas (Sinterklaas) feast.
</item 76>

<item 77>
Late Middle Ages
The main representatives of the new style, often referred to as ars nova as opposed to the ars antiqua, were the composers Philippe de Vitry and Guillaume de
Machaut. In Italy, where the Provençal troubadours had also found refuge, the corresponding period goes under the name of trecento, and the leading composers
were Giovanni da Cascia, Jacopo da Bologna and Francesco Landini. Prominent reformer of Orthodox Church music from the first half of 14th century was John
Kukuzelis; he also introduced a system of notation widely used in the Balkans in the following centuries.
</item 77>

<item 78>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 78>

<item 79>
Normans
The Norman dynasty had a major political, cultural and military impact on medieval Europe and even the Near East. The Normans were famed for their martial
spirit and eventually for their Christian piety, becoming exponents of the Catholic orthodoxy into which they assimilated. They adopted the Gallo-Romance
language of the Frankish land they settled, their dialect becoming known as Norman, Normaund or Norman French, an important literary language. The Duchy of
Normandy, which they formed by treaty with the French crown, was a great fief of medieval France, and under Richard I of Normandy was forged into a cohesive and
formidable principality in feudal tenure. The Normans are noted both for their culture, such as their unique Romanesque architecture and musical traditions, and
for their significant military accomplishments and innovations. Norman adventurers founded the Kingdom of Sicily under Roger II after conquering southern Italy
on the Saracens and Byzantines, and an expedition on behalf of their duke, William the Conqueror, led to the Norman conquest of England at the Battle of
Hastings in 1066.
</item 79>

<item 80>
Czech language
Czech, the official language of the Czech Republic (a member of the European Union since 2004), is one of the EU's official languages and the 2012 Eurobarometer
survey found that Czech was the foreign language most often used in Slovakia. Economist Jonathan van Parys collected data on language knowledge in Europe for
the 2012 European Day of Languages. The five countries with the greatest use of Czech were the Czech Republic (98.77 percent), Slovakia (24.86 percent),
Portugal (1.93 percent), Poland (0.98 percent) and Germany (0.47 percent).
</item 80>

<item 81>
Apollonian and Dionysian
Although the use of the concepts of the Apollonian and Dionysian is linked to Nietzsche's The Birth of Tragedy, the terms were used before him in German
culture. The poet Hölderlin spoke of them, while Winckelmann talked of Bacchus, the god of wine. Rudolf Steiner as well treated in depth of the Apollonian and
Dionysian (called ``Apollinisches und Dionysisches ''in German) and placed them in the general history and spiritual evolution of mankind.
</item 81>

<item 82>
Race (human categorization)
Coop et al. (2009) found "a selected allele that strongly differentiates the French from both the Yoruba and Han could be strongly clinal across Europe, or at
high frequency in Europe and absent elsewhere, or follow any other distribution according to the geographic nature of the selective pressure. However, we see
that the global geographic distributions of these putatively selected alleles are largely determined simply by their frequencies in Yoruba, French and Han
(Figure 3). The global distributions fall into three major geographic patterns that we interpret as non-African sweeps, west Eurasian sweeps and East Asian
sweeps, respectively."
</item 82>

<item 83>
Paris
By the end of the Western Roman Empire, the town was known simply as Parisius in Latin and Paris in French. Christianity was introduced in the middle of the 3rd
century AD. According to tradition, it was brought by Saint Denis, the first Bishop of Paris. When he refused to renounce his faith, he was beheaded on the hill
which became known as the "Mountain of Martyrs" (Mons Martyrum), eventually "Montmartre". His burial place became an important religious shrine; the Basilica of
Saint-Denis was built there and became the burial place of the French Kings.
</item 83>

<item 84>
La naissance d'Osiris
La naissance d'Osiris, ou La fête Pamilie ("The Birth of Osiris, or The Festival of Pamylia") is a one-act opera by Jean-Philippe Rameau, first performed on 12
October 1754 at Fontainebleau to celebrate the birth of the future King Louis XVI. The libretto is by Rameau's frequent collaborator Louis de Cahusac. Cahusac
styled the work a "ballet allégorique" ("allegorical ballet"), but it is usually categorised as an "acte de ballet". Its slender plot tells of Jupiter's
announcement to a group of Egyptian shepherds of the birth of the god Osiris, who symbolises the baby prince. The piece may have started life as part of a
larger work, "Les beaux jours de l'Amour", an "opéra-ballet" Rameau and Cahusac planned but never completed for reasons which are still uncertain.
</item 84>

<item 85>
Texar's Revenge, or, North Against South
Texar's Revenge, or, North Against South () is the full title of the English translation of the novel written by the French science-fiction author Jules Verne,
and centers on the story of James Burbank, an antislavery northerner living near Jacksonville, Florida, and Texar, a pro-slavery southerner who holds a vendetta
against Burbank. Originally published in France in 1887, the book received a tepid reaction upon its release in the United States, partly because of Verne's
inexpertise regarding some details of the American Civil War, and has since fallen into obscurity compared to many of Verne's other works.
</item 85>

<item 86>
Switzerland
Switzerland has four official languages: principally German (63.5% total population share, with foreign residents, in 2013); French (22.5%) in the west; and
Italian (8.1%) in the south. The fourth official language, Romansh (0.5%), is a Romance language spoken locally in the southeastern trilingual canton of
Graubünden, and is designated by Article 4 of the Federal Constitution as a national language along with German, French, and Italian, and in Article 70 as an
official language if the authorities communicate with persons who speak Romansh. However, federal laws and other official acts do not need to be decreed in
Romansh.
</item 86>

<item 87>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 87>

<item 88>
Volksbühne
The Volksbühne was built during the years 1913 to 1914 and was designed by Oskar Kaufmann, with integrated sculpture by Franz Metzner. It opened on December 30,
1914 and has its origin in an organization known as the "Freie Volksbühne" ("Free People's Theater") founded in 1890 by Bruno Wille and Wilhelm Bölsche, which
sketched out the vision for a theater "of the people" in 1892. The goal of the organization was to promote the naturalist plays of the day at prices accessible
to the common worker. The original slogan inscribed on the edifice was "Die Kunst dem Volke" ("Art to the people"). During World War II, the theatre was heavily
damaged like much of the rest of Berlin. From 1950 to 1954, it was rebuilt according to the design of architect Hans Richter.
</item 88>

<item 89>
Political philosophy
Political and economic relations were drastically influenced by these theories as the concept of the guild was subordinated to the theory of free trade, and
Roman Catholic dominance of theology was increasingly challenged by Protestant churches subordinate to each nation-state, which also (in a fashion the Roman
Catholic Church often decried angrily) preached in the vulgar or native language of each region. However, the enlightenment was an outright attack on religion,
particularly Christianity. The most outspoken critic of the church in France was François Marie Arouet de Voltaire, a representative figure of the
enlightenment. After Voltaire, religion would never be the same again in France.
</item 89>

<item 90>
Petrus Ramus
Petrus Ramus (; Anglicized to Peter Ramus ; 1515 – 26 August 1572) was an influential French humanist, logician, and educational reformer. A Protestant convert,
he was one of the most prominent victims of the St. Bartholomew's Day massacre.
</item 90>

<item 91>
Paris
Romantic-era composers (in Paris) include Hector Berlioz (La Symphonie fantastique), Charles Gounod (Faust), Camille Saint-Saëns (Samson et Delilah), Léo
Delibes (Lakmé) and Jules Massenet (Thaïs), among others. Georges Bizet's Carmen premiered 3 March 1875. Carmen has since become one of the most popular and
frequently-performed operas in the classical canon; Impressionist composers Claude Debussy ((La Mer) and Maurice Ravel (Boléro) also made significant
contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms. Foreign-born composers have made their homes
in Paris and have made significant contributions both with their works and their influence. They include Frédéric Chopin (Poland), Franz Liszt (Hungary),
Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
</item 91>

<item 92>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 92>

<item 93>
French colonization of the Americas
In 1718, there were only 700 Europeans in Louisiana. The Mississippi Company arranged for ships to bring 800 more, who landed in Louisiana in 1718, doubling the
European population. John Law encouraged Germans, particularly Germans of the Alsatian region who had recently fallen under French rule, and the Swiss to
emigrate.
</item 93>

<item 94>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 94>

<item 95>
Catalan language
Catalan shares many traits with its neighboring Romance languages. However, despite being mostly situated in the Iberian Peninsula, Catalan differs more from
Iberian Romance (such as Spanish and Portuguese) in terms of vocabulary, pronunciation, and grammar than from Gallo-Romance (Occitan, French, Gallo-Italic
languages, etc.). These similarities are most notable with Occitan.
</item 95>

<item 96>
Strasbourg
With a population of 768,868 in 2012, Strasbourg's metropolitan area (only the part of the metropolitan area on French territory) is the ninth largest in France
and home to 13% of the ACAL region's inhabitants. The transnational Eurodistrict Strasbourg-Ortenau had a population of 915,000 inhabitants in 2014.
</item 96>

<item 97>
Humanism
After 1517, when the new invention of printing made these texts widely available, the Dutch humanist Erasmus, who had studied Greek at the Venetian printing
house of Aldus Manutius, began a philological analysis of the Gospels in the spirit of Valla, comparing the Greek originals with their Latin translations with a
view to correcting errors and discrepancies in the latter. Erasmus, along with the French humanist Jacques Lefèvre d'Étaples, began issuing new translations,
laying the groundwork for the Protestant Reformation. Henceforth Renaissance humanism, particularly in the German North, became concerned with religion, while
Italian and French humanism concentrated increasingly on scholarship and philology addressed to a narrow audience of specialists, studiously avoiding topics
that might offend despotic rulers or which might be seen as corrosive of faith. After the Reformation, critical examination of the Bible did not resume until
the advent of the so-called Higher criticism of the 19th-century German Tübingen school.
</item 97>

<item 98>
La Rosiere de Pessac
La Rosière de Pessac (The Virgin of Pessac) is the title of two hour-long films directed by Jean Eustache (in 1968 and 1979 respectively). The films cover an
annual ceremony, held in Eustache's place of birth, in which the mayor and his associates nominate a girl as the town's most virtuous. Thus, the girls chosen in
those two years are eponymous subjects of these documentaries.
</item 98>

<item 99>
Dialect
The Low German varieties spoken in Germany are often counted among the German dialects. This reflects the modern situation where they are roofed by standard
German. This is different from the situation in the Middle Ages when Low German had strong tendencies towards an ausbau language.
</item 99>

<item 100>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 100>
=== END ITEM id=7fe4c29a0d06eab3 ===
