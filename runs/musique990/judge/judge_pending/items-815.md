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

This file has 5 items.

=== ITEM id=a9c9dfa990f8e5d5 ===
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
Paris
In the late 12th-century, a school of polyphony was established at the Notre-Dame. A group of Parisian aristocrats, known as Trouvères, became known for their
poetry and songs. Troubadors were also popular. During the reign of Francois I, the lute became popular in the French court, and a national musical printing
house was established. During the Renaissance era, the French Boleroroyals "disported themselves in masques, ballets, allegorical dances, recitals, and opera
and comedy". Baroque-era composers include Jean-Baptiste Lully, Jean-Philippe Rameau, and François Couperin and were popular. The Conservatoire de Musique de
Paris was founded in 1795. By 1870, Paris had become an important centre for symphony, ballet and operatic music.
</item 1>

<item 2>
Sprachgitter
Sprachgitter is a 1959 German-language poetry collection by Paul Celan, published by S. Fischer Verlag. It was translated to English by Joachim Groschel in 1971
as Speech-Grille, and as Language Mesh by Michael Hamburger in 1988.
</item 2>

<item 3>
Huguenots
Frederick William, Elector of Brandenburg, invited Huguenots to settle in his realms, and a number of their descendants rose to positions of prominence in
Prussia. Several prominent German military, cultural, and political figures were ethnic Huguenot, including poet Theodor Fontane, General Hermann von François,
the hero of the First World War Battle of Tannenberg, Luftwaffe General and fighter ace Adolf Galland, Luftwaffe flying ace Hans-Joachim Marseille, and famed
U-boat captain Lothar von Arnauld de la Perière. The last Prime Minister of the (East) German Democratic Republic, Lothar de Maizière, is also a descendant of a
Huguenot family, as is the German Federal Minister of the Interior, Thomas de Maizière.
</item 3>

<item 4>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 4>

<item 5>
Strasbourg
The Bibliothèque nationale et universitaire (BNU) is, with its collection of more than 3,000,000 titles, the second largest library in France after the
Bibliothèque nationale de France. It was founded by the German administration after the complete destruction of the previous municipal library in 1871 and holds
the unique status of being simultaneously a students' and a national library. The Strasbourg municipal library had been marked erroneously as "City Hall" in a
French commercial map, which had been captured and used by the German artillery to lay their guns. A librarian from Munich later pointed out "...that the
destruction of the precious collection was not the fault of a German artillery officer, who used the French map, but of the slovenly and inaccurate scholarship
of a Frenchman."
</item 5>

<item 6>
Huguenots
Prince Louis de Condé, along with his sons Daniel and Osias,[citation needed] arranged with Count Ludwig von Nassau-Saarbrücken to establish a Huguenot
community in present-day Saarland in 1604. The Count supported mercantilism and welcomed technically skilled immigrants into his lands, regardless of their
religion. The Condés established a thriving glass-making works, which provided wealth to the principality for many years. Other founding families created
enterprises based on textiles and such traditional Huguenot occupations in France. The community and its congregation remain active to this day, with
descendants of many of the founding families still living in the region. Some members of this community emigrated to the United States in the 1890s.
</item 6>

<item 7>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 7>

<item 8>
André Jolivet
André Jolivet (, 8 August 1905 – 20 December 1974) was a French composer. Known for his devotion to French culture and musical thought, Jolivet drew on his
interest in acoustics and atonality, as well as both ancient and modern musical influences, particularly on instruments used in ancient times. He composed in a
wide variety of forms for many different types of ensembles.
</item 8>

<item 9>
Petrus Ramus
Petrus Ramus (; Anglicized to Peter Ramus ; 1515 – 26 August 1572) was an influential French humanist, logician, and educational reformer. A Protestant convert,
he was one of the most prominent victims of the St. Bartholomew's Day massacre.
</item 9>

<item 10>
Culture
Matthew Arnold contrasted "culture" with anarchy; other Europeans, following philosophers Thomas Hobbes and Jean-Jacques Rousseau, contrasted "culture" with
"the state of nature". According to Hobbes and Rousseau, the Native Americans who were being conquered by Europeans from the 16th centuries on were living in a
state of nature; this opposition was expressed through the contrast between "civilized" and "uncivilized." According to this way of thinking, one could classify
some countries and nations as more civilized than others and some people as more cultured than others. This contrast led to Herbert Spencer's theory of Social
Darwinism and Lewis Henry Morgan's theory of cultural evolution. Just as some critics have argued that the distinction between high and low cultures is really
an expression of the conflict between European elites and non-elites, some critics have argued that the distinction between civilized and uncivilized people is
really an expression of the conflict between European colonial powers and their colonial subjects.
</item 10>

<item 11>
Carnival
The Carnival of Malmedy is locally called Cwarmê. Even if Malmedy is located in the east Belgium, near the German-speaking area, the Cwarmê is a pure walloon
and Latin carnival. The celebration takes place during 4 days before the Shrove Tuesday. The Cwarmê Sunday is the most important and insteresting to see. All
the old traditional costumes parade in the street. The Cwarmê is a "street carnival" and is not only a parade. People who are disguised pass through the crowd
and perform a part of the traditional costume they wear. The famous traditional costumes at the Cwarmê of Malmedy are the Haguète, the Longuès-Brèsses and the
Long-Né.
</item 11>

<item 12>
Lockroy
Born in Turin as the son of Baron General Henri Simon, who forbade his son's use of his surname in an artistic career, Joseph-Philippe Simon began as an actor
under the pseudonym Lockroy at the Odéon-Théâtre de l'Europe and the Comédie-Française in Paris before devoting himself entirely to writing. For a few months in
1848 he served as provisional administrator of the Comédie-Française.
</item 12>

<item 13>
Cortébert
Cortébert is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 13>

<item 14>
Carnival
Some Belgian cities hold Carnivals during Lent. One of the best-known is Stavelot, where the Carnival de la Laetare takes place on Laetare Sunday, the fourth
Sunday of Lent. The participants include the Blancs-Moussis, who dress in white, carry long red noses and parade through town attacking bystanders with confetti
and dried pig bladders. The town of Halle also celebrates on Laetare Sunday. Belgium's oldest parade is the Carnival Parade of Maaseik, also held on Laetare
Sunday, which originated in 1865.
</item 14>

<item 15>
Normans
The Normans (Norman: Nourmands; French: Normands; Latin: Normanni) were the people who in the 10th and 11th centuries gave their name to Normandy, a region in
France. They were descended from Norse ("Norman" comes from "Norseman") raiders and pirates from Denmark, Iceland and Norway who, under their leader Rollo,
agreed to swear fealty to King Charles III of West Francia. Through generations of assimilation and mixing with the native Frankish and Roman-Gaulish
populations, their descendants would gradually merge with the Carolingian-based cultures of West Francia. The distinct cultural and ethnic identity of the
Normans emerged initially in the first half of the 10th century, and it continued to evolve over the succeeding centuries.
</item 15>

<item 16>
Germans
By the Middle Ages, large numbers of Jews lived in the Holy Roman Empire and had assimilated into German culture, including many Jews who had previously
assimilated into French culture and had spoken a mixed Judeo-French language. Upon assimilating into German culture, the Jewish German peoples incorporated
major parts of the German language and elements of other European languages into a mixed language known as Yiddish. However tolerance and assimilation of Jews
in German society suddenly ended during the Crusades with many Jews being forcefully expelled from Germany and Western Yiddish disappeared as a language in
Germany over the centuries, with German Jewish people fully adopting the German language.
</item 16>

<item 17>
Thuringia
During the Middle Ages, Thuringia was situated at the border between Germanic and Slavic territories, marked by the Saale river. The Ostsiedlung movement led to
the assimilation of Slavic people between the 11th and the 13th century under German rule. The population growth increased during the 18th century and stayed
high until World War I, before it slowed within the 20th century and changed to a decline since 1990. Since the beginning of Urbanisation around 1840, the
Thuringian cities have higher growth rates resp. smaller rates of decline than rural areas (many villages lost half of their population since 1950, whereas the
biggest cities (Erfurt and Jena) keep growing).
</item 17>

<item 18>
Toul
In 612, King Theudebert II of Austrasia was defeated by King Theuderic II of Burgundy near Toul. By the Treaty of Meerssen of 870, Toul became part of East
Francia, the later Holy Roman Empire. During the High Middle Ages, it became a Free Imperial City. Toul was annexed to France by King Henry II in 1552; this was
recognized by the Holy Roman Empire in the Peace of Westphalia of 1648. It then was a part of the French province of the Three Bishoprics.
</item 18>

<item 19>
Dutch language
Until roughly the 16th century, speakers of all the varieties of the West Germanic languages from the mouth of the Rhine to the Alps had been accustomed to
refer to their native speech as Dietsch, (Neder)duyts or some other cognate of theudisk. This let inevitably to confusion since similar terms referred to
different languages. Therefore, in the 16th century, a differentiation took place. Owing to Dutch commercial and colonial rivalry in the 16th and 17th
centuries, the English term came to refer exclusively to the Dutch. A notable exception is Pennsylvania Dutch, which is a West Central German variety called
Deitsch by its speakers. Jersey Dutch, on the other hand, as spoken until the 1950s in New Jersey, is a Dutch-based creole.
</item 19>

<item 20>
Huguenots
One of the most prominent Huguenot refugees in the Netherlands was Pierre Bayle. He started teaching in Rotterdam, where he finished writing and publishing his
multi-volume masterpiece, Historical and Critical Dictionary. It became one of the 100 foundational texts of the US Library of Congress. Some Huguenot
descendants in the Netherlands may be noted by French family names, although they typically use Dutch given names. Due to the Huguenots' early ties with the
leadership of the Dutch Revolt and their own participation, some of the Dutch patriciate are of part-Huguenot descent. Some Huguenot families have kept alive
various traditions, such as the celebration and feast of their patron Saint Nicolas, similar to the Dutch Sint Nicolaas (Sinterklaas) feast.
</item 20>

<item 21>
Normans
The Norman dynasty had a major political, cultural and military impact on medieval Europe and even the Near East. The Normans were famed for their martial
spirit and eventually for their Christian piety, becoming exponents of the Catholic orthodoxy into which they assimilated. They adopted the Gallo-Romance
language of the Frankish land they settled, their dialect becoming known as Norman, Normaund or Norman French, an important literary language. The Duchy of
Normandy, which they formed by treaty with the French crown, was a great fief of medieval France, and under Richard I of Normandy was forged into a cohesive and
formidable principality in feudal tenure. The Normans are noted both for their culture, such as their unique Romanesque architecture and musical traditions, and
for their significant military accomplishments and innovations. Norman adventurers founded the Kingdom of Sicily under Roger II after conquering southern Italy
on the Saracens and Byzantines, and an expedition on behalf of their duke, William the Conqueror, led to the Norman conquest of England at the Battle of
Hastings in 1066.
</item 21>

<item 22>
Middle Ages
Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and
comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de
geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth
(d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von
Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the
kings of England.
</item 22>

<item 23>
Carnival
In Argentina, the most representative Carnival performed is the so-called Murga, although other famous Carnivals, more like Brazil's, are held in Argentine
Mesopotamia and the North-East. Gualeguaychú in the east of Entre Ríos province is the most important Carnival city and has one of the largest parades. It
adopts a musical background similar to Brazilian or Uruguayan Carnival. Corrientes is another city with a Carnival tradition. Chamame is a popular musical
style. In all major cities and many towns throughout the country, Carnival is celebrated.
</item 23>

<item 24>
Heinrich Gross (rabbi)
Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a
pupil in rabbinical literature of Judah Aszod.
</item 24>

<item 25>
Czech language
Around the sixth century AD, a tribe of Slavs arrived in a portion of Central Europe. According to legend they were led by a hero named Čech, from whom the word
"Czech" derives. The ninth century brought the state of Great Moravia, whose first ruler (Rastislav of Moravia) invited Byzantine ruler Michael III to send
missionaries in an attempt to reduce the influence of East Francia on religious and political life in his country. These missionaries, Constantine and
Methodius, helped to convert the Czechs from traditional Slavic paganism to Christianity and established a church system. They also brought the Glagolitic
alphabet to the West Slavs, whose language was previously unwritten. This language, later known as Proto-Czech, was beginning to separate from its fellow West
Slavic hatchlings Proto-Slovak, Proto-Polish and Proto-Sorbian. Among other features, Proto-Czech was marked by its ephemeral use of the voiced velar fricative
consonant (/ɣ/) and consistent stress on the first syllable.
</item 25>

<item 26>
Strasbourg
Strasbourg (/ˈstræzbɜːrɡ/, French pronunciation: ​[stʁaz.buʁ, stʁas.buʁ]; Alsatian: Strossburi; German: Straßburg, [ˈʃtʁaːsbʊɐ̯k]) is the capital and largest
city of the Alsace-Champagne-Ardenne-Lorraine (ACAL) region in eastern France and is the official seat of the European Parliament. Located close to the border
with Germany, it is the capital of the Bas-Rhin département. The city and the region of Alsace were historically predominantly Alemannic-speaking, hence the
city's Germanic name. In 2013, the city proper had 275,718 inhabitants, Eurométropole de Strasbourg (Greater Strasbourg) had 475,934 inhabitants and the
Arrondissement of Strasbourg had 482,384 inhabitants.
</item 26>

<item 27>
Middle Ages
By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
</item 27>

<item 28>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 28>

<item 29>
Dialect
The Low German varieties spoken in Germany are often counted among the German dialects. This reflects the modern situation where they are roofed by standard
German. This is different from the situation in the Middle Ages when Low German had strong tendencies towards an ausbau language.
</item 29>

<item 30>
Huguenots
A term used originally in derision, Huguenot has unclear origins. Various hypotheses have been promoted. The nickname may have been a combined reference to the
Swiss politician Besançon Hugues (died 1532) and the religiously conflicted nature of Swiss republicanism in his time, using a clever derogatory pun on the name
Hugues by way of the Dutch word Huisgenoten (literally housemates), referring to the connotations of a somewhat related word in German Eidgenosse (Confederates
as in "a citizen of one of the states of the Swiss Confederacy"). Geneva was John Calvin's adopted home and the centre of the Calvinist movement. In Geneva,
Hugues, though Catholic, was a leader of the "Confederate Party", so called because it favoured independence from the Duke of Savoy through an alliance between
the city-state of Geneva and the Swiss Confederation.
</item 30>

<item 31>
Carantania
In 828, Carantania finally became a margraviate of the Carolingian Empire. The local princes were deposed for following the anti-Frankish rebellion of the Lower
Pannonian prince Ljudevit Posavski and replaced by a Germanic (primarily Bavarian) ascendancy. By the 843 Treaty of Verdun, it passed into the hands of Louis
the German (804–876) who, according to the "Annales Fuldenses" (863), gave the title of a "prefect of the Carantanians" ("praelatus Carantanis") to his eldest
son Carloman. In 887 Arnulf of Carinthia (850–899), a grandson of Louis the German, assumed his title of King of the East Franks and became the first Duke of
Carinthia.
</item 31>

<item 32>
Trotta (film)
Trotta is a 1971 West German film directed by Johannes Schaaf. It is based on the 1938 novel "Die Kapuzinergruft" ("The Emperor's Tomb") by Austrian author
Joseph Roth. It was chosen as West Germany's official submission to the 45th Academy Awards for Best Foreign Language Film, but did not manage to receive a
nomination. It was also entered into the 1972 Cannes Film Festival.
</item 32>

<item 33>
Fol-de-Rol
Fol-de-Rol is a prime-time family variety special in the USA that was set at a medieval fair, produced by Sid and Marty Krofft and based on their 1968 live
puppet show. It was broadcast by ABC on February 27, 1972. It was directed by Tony Charmoli and scripted by David Robison, Les Pine, Jerry Mayer and Dennis
Kleinhole.
</item 33>

<item 34>
Dutch language
In the United States, an almost extinct dialect of Dutch, Jersey Dutch, spoken by descendants of 17th-century Dutch settlers in Bergen and Passaic counties, was
still spoken as late as 1921. Other Dutch-based creole languages once spoken in the Americas include Mohawk Dutch (in Albany, New York), Berbice (in Guyana),
Skepi (in Essequibo, Guyana) and Negerhollands (in the United States Virgin Islands). Pennsylvania Dutch is not a member of the set of Dutch dialects and is
less misleadingly called Pennsylvania German.
</item 34>

<item 35>
Jean Lambert-Rucki
Born in 1888 in Kraków, Poland, Jean Lambert-Rucki was the youngest of a large family. He was eleven years old when his father died suddenly. A child prodigy,
he earned a living by making portraits that surprised the Bourgeoisie of Kraków.
</item 35>

<item 36>
Dutch language
Dutch dialects and regional languages are not spoken as often as they used to be. Recent research by Geert Driessen shows that the use of dialects and regional
languages among both Dutch adults and youth is in heavy decline. In 1995, 27 percent of the Dutch adult population spoke a dialect or regional language on a
regular basis, while in 2011 this was no more than 11 percent. In 1995, 12 percent of the primary school aged children spoke a dialect or regional language,
while in 2011 this had declined to 4 percent. Of the three officially recognized regional languages Limburgish is spoken most (in 2011 among adults 54%, among
children 31%) and Dutch Low Saxon least (adults 15%, children 1%); Frisian occupies a middle position (adults 44%, children 22%).
</item 36>

<item 37>
Rotrude
Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to
Hildegard.
</item 37>

<item 38>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 38>

<item 39>
Paris
By the end of the Western Roman Empire, the town was known simply as Parisius in Latin and Paris in French. Christianity was introduced in the middle of the 3rd
century AD. According to tradition, it was brought by Saint Denis, the first Bishop of Paris. When he refused to renounce his faith, he was beheaded on the hill
which became known as the "Mountain of Martyrs" (Mons Martyrum), eventually "Montmartre". His burial place became an important religious shrine; the Basilica of
Saint-Denis was built there and became the burial place of the French Kings.
</item 39>

<item 40>
Apollonian and Dionysian
Although the use of the concepts of the Apollonian and Dionysian is linked to Nietzsche's The Birth of Tragedy, the terms were used before him in German
culture. The poet Hölderlin spoke of them, while Winckelmann talked of Bacchus, the god of wine. Rudolf Steiner as well treated in depth of the Apollonian and
Dionysian (called ``Apollinisches und Dionysisches ''in German) and placed them in the general history and spiritual evolution of mankind.
</item 40>

<item 41>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 41>

<item 42>
Dialect
Modern Nationalism, as developed especially since the French Revolution, has made the distinction between "language" and "dialect" an issue of great political
importance. A group speaking a separate "language" is often seen as having a greater claim to being a separate "people", and thus to be more deserving of its
own independent state, while a group speaking a "dialect" tends to be seen not as "a people" in its own right, but as a sub-group, part of a bigger people,
which must content itself with regional autonomy.[citation needed] The distinction between language and dialect is thus inevitably made at least as much on a
political basis as on a linguistic one, and can lead to great political controversy, or even armed conflict.
</item 42>

<item 43>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 43>

<item 44>
Cormoret
Cormoret is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 44>

<item 45>
André Lichtenberger
André Lichtenberger (29 November 1870, Strasbourg – 23 March 1940, Paris) was a French novelist and sociologist. He held a Doctor of Letters in history. He was
the son of theologian Frédéric Auguste Lichtenberger.
</item 45>

<item 46>
Paul Leo
Paul Leo was the youngest son of the Classical Philologist Friedrich Leo (1851-1914) and Cécile Leo née Hensel (1858-1928). Both parents came from families who
were assimilated German Jews, having converted to Lutheranism in the early 19th century. After the death of their father, the family lived in reduced
circumstances that were made worse by the Depression of the 1920s.
</item 46>

<item 47>
Ashkenazi Jews
France's blended Jewish community is typical of the cultural recombination that is going on among Jews throughout the world. Although France expelled its
original Jewish population in the Middle Ages, by the time of the French Revolution, there were two distinct Jewish populations. One consisted of Sephardic
Jews, originally refugees from the Inquisition and concentrated in the southwest, while the other community was Ashkenazi, concentrated in formerly German
Alsace, and speaking mainly Yiddish. The two communities were so separate and different that the National Assembly emancipated them separately in 1790 and 1791.
</item 47>

<item 48>
Mart Stam
His style of design has been classified as New Objectivity, an art movement formed during the depression in 1920's Germany, as a counter-movement and an out
growth of Expressionism.
</item 48>

<item 49>
Middle Ages
Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did
development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen
and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as
Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy,
imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for
scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning.
New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of
the Roman Empire into a more flexible form to fit the needs of the church and government.
</item 49>

<item 50>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 50>
=== END ITEM id=a9c9dfa990f8e5d5 ===

=== ITEM id=82bb0ba4ee5fd09c ===
Gold sentences and facts:
Sentence 0: Katharine Smith Salisbury (July 8, 1813 – February 1, 1900) was a sister to Joseph Smith and an early convert in the Latter Day Saint movement.
  Fact 0.0: Katharine Smith Salisbury was born on July 8, 1813.
  Fact 0.1: Katharine Smith Salisbury died on February 1, 1900.
  Fact 0.2: Katharine Smith Salisbury was a sister to Joseph Smith.
  Fact 0.3: Katharine Smith Salisbury was an early convert in the Latter Day Saint movement.
Sentence 1: History of Joseph Smith by His Mother is a biography of Joseph Smith, founder of the Latter Day Saint movement, according to his mother, Lucy Mack Smith. It was originally titled Biographical Sketches of Joseph Smith, the Prophet, and His Progenitors for Many Generations and was published by Orson Pratt in Liverpool in 1853.
  Fact 1.0: History of Joseph Smith by His Mother is a biography of Joseph Smith.
  Fact 1.1: Joseph Smith was the founder of the Latter Day Saint movement.
  Fact 1.2: History of Joseph Smith by His Mother is, according to his mother Lucy Mack Smith, a biography of Joseph Smith.
  Fact 1.3: History of Joseph Smith by His Mother was originally titled Biographical Sketches of Joseph Smith, the Prophet, and His Progenitors for Many Generations.
  Fact 1.4: History of Joseph Smith by His Mother was published by Orson Pratt in Liverpool in 1853.

Retrieved items:
<item 1>
Mary Birdsall
Mary B. Thistlethwaite Birdsall (1828–1894) was born in Pennsylvania to English immigrants. She grew up on a farm near Richmond, Indiana, where she married
Thomas Birdsall in 1848. They had three sons together. She was a journalist, a suffragist, and a temperance worker. She began her journalism career as the
woman's editor at the "Indiana Farmer" newspaper. For about five years she owned "The Lily", a newspaper for women, which she purchased from suffragist Amelia
Bloomer in 1854. She helped organize the second women's rights convention in Indiana. At that Indiana Convention in 1852, she was elected to be secretary for
the newly formed Indiana Woman's Suffrage Association (IWSA), eventually becoming president of the organization. Birdsall was a vice-president at the fourth
National Women's Rights Convention in Cleveland, Ohio, in 1853. She was among the first three women to address the Indiana legislature to present the 1859
Women's Rights Petition, speaking for a half-hour in support of women's suffrage.
</item 1>

<item 2>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 2>

<item 3>
Katharine Sergava
Katharine Sergava (July 30, 1910 in Tbilisi, Georgia – November 26, 2005. Married name: Katharine Sergava Sznycer) was an actress and dancer.
</item 3>

<item 4>
Katharine Smith Salisbury
Katharine Smith Salisbury (July 8, 1813 – February 1, 1900) was a sister to Joseph Smith and an early convert in the Latter Day Saint movement.
</item 4>

<item 5>
Kate Kellaway
The daughter of the Australians Bill and Deborah Kellaway, she is the older sister of the journalist Lucy Kellaway. Both siblings were educated at the Camden
School for Girls, where their mother was a teacher, and at Lady Margaret Hall, Oxford, where Kate Kellaway read English.
</item 5>

<item 6>
Anna Claypoole Peale
Anna Claypoole Peale was born on March 6, 1791, in Philadelphia, Pennsylvania, to James Peale (1749–1831) and Mary Chambers Claypoole Peale (1753–1829). Anna
was the fourth of six children, and the third daughter. Her siblings were: Jane Ramsay (1785–1834), Maria (1787–1866), James Jr. (1789–1876), Margaretta
Angelica (1795–1882), Sarah Miriam (Sally) (1800–1885) and Eleanor. Anna was the only child to carry the Claypoole name, and used it throughout her career.
</item 6>

<item 7>
Katharine Brown
Katharine Brown (born 7 April 1987) is a Scottish model and beauty pageant titleholder who was crowned Miss Scotland 2009 and Miss United Kingdom 2010.
Katharine attended Dunblane High School.
</item 7>

<item 8>
Sarah Osborne
All three women were considered social outcasts, albeit for different reasons. Tituba was an enslaved woman for Samuel Parris and his family; she and Sarah Good
were both poor women, whereas Osborne was not. Osborne had not attended church in almost three years due to a long illness, and was still dealing with legal
issues with the Putnam family. The accusations against Osborne likely were the product of powerful suggestions from the Putnam family. The warrant for Sarah
Osborne's arrest was written for March 1, 1692. She was to be placed in the Boston jails for the duration of her examinations and trials and was sent to Boston
along with Tituba and Sarah Good on March 7th, 1692. During her examinations, she claimed she was innocent and denied being involved with evil spirits or
hurting the children. She did not confess, nor did she accuse anyone else. This contrasts Tituba's account, who confessed to witchcraft and claimed that Osborne
and Sarah Good participated in witchcraft with her. Osborne died in jail on May 10, 1692, believed to have been 49 years of age.
</item 8>

<item 9>
Rhoda Delaval
Rhoda Delaval was born on 1 July 1725 to Captain Francis Blake Delaval (the elder) and Rhoda Apreece and baptized at St George's, Hanover Square in London on 22
July 1725. She was their oldest daughter of 12 children. Her siblings were Anne Hussey, Mary Elizabeth, Sarah, Robert, George, Henry, Ralph, Francis, Edward,
Thomas, John. Two years after her birth, her brother, Sir Francis Blake Delaval (the younger) (1727–1771) was born. A brother George, who died as a young adult,
also pursued the art of painting with her instructor, Arthur Pond. She was known to be a talented, beautiful woman. One of her sisters was Sarah, Countess of
Mexborough.
</item 9>

<item 10>
Minnie Cumnock Blodgett
Minnie Cumnock Blodgett (1862–1931) graduated from Vassar College in 1884, later becoming a trustee (1917–1931). She is the mother of Katharine Blodgett Hadley
(VC '20), who was also a Vassar trustee (1942–1954), and was chairman of the Board (1945–1952).
</item 10>
=== END ITEM id=82bb0ba4ee5fd09c ===

=== ITEM id=2b14431430c4704d ===
Gold sentences and facts:
Sentence 0: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 0.0: "Dunn Dunn" was produced by Born Immaculate and DJ Pooh.
  Fact 0.1: "Dunn Dunn" is the second single from Shawty Lo's debut solo album, "Units in the City".
  Fact 0.2: Part of Shawty Lo's third single, "Foolish," is played at the end of the video.
  Fact 0.3: At the end of the video, "to be continued" is seen on the screen.
Sentence 1: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 1.0: Jeremy F. Gilmer feared that Atlanta would become the target of a major Union invasion.
  Fact 1.1: In 1864, Atlanta became the target of a major Union invasion.
  Fact 1.2: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 1.3: The battles included the Battle of Peachtree Creek.
  Fact 1.4: The battles included the Battle of Atlanta.
  Fact 1.5: The battles included the Battle of Ezra Church.
  Fact 1.6: The battles included the Battle of Jonesboro.
  Fact 1.7: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 1.8: Hood's evacuation of Atlanta followed a five-week siege mounted by Union Gen. William Sherman.
  Fact 1.9: On September 1, 1864, Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 2: The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks declined over a decade.
  Fact 2.0: In 2010, the city's population was 44% white.
  Fact 2.1: In 2010, the city's population was 33.3% non-Hispanic white.
  Fact 2.2: In 2010, the city's population was 25.5% black.
  Fact 2.3: In 2010, the city's population was 23% non-Hispanic black.
  Fact 2.4: In 2010, 0.7% of the city's population was Native American.
  Fact 2.5: In 2010, 12.7% of the city's population was Asian.
  Fact 2.6: Hispanics of any race represented 28.6% of the city's population in 2010.
  Fact 2.7: Asians were the fastest-growing segment of the city's population between 2000 and 2010.
  Fact 2.8: The non-Hispanic white population declined 3 percent.
  Fact 2.9: The non-Hispanic white decline was the smallest recorded decline in decades.
  Fact 2.10: For the first time since the Civil War, the number of blacks declined over a decade.
  Fact 2.11: The number of blacks declined over a decade for the first time since the Civil War.
Sentence 3: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 3.0: The discography is of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia.
  Fact 3.1: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 3.2: The discography of Shawty Lo consists of one studio album.
  Fact 3.3: The discography of Shawty Lo consists of one posthumous album.
  Fact 3.4: The discography of Shawty Lo consists of 15 mixtapes.
  Fact 3.5: The discography of Shawty Lo consists of 20 singles.
  Fact 3.6: The 20 singles include 12 as a featured artist.

Retrieved items:
<item 1>
Dunbar Hospital
The Dunbar Hospital was the first hospital for the black community in Detroit, Michigan. It is located at 580 Frederick Street, and is currently the
administrative headquarters of the Detroit Medical Society. It was listed on the National Register of Historic Places in 1979.
</item 1>

<item 2>
South Bronx
The phrase ``The Bronx is burning, ''attributed to Howard Cosell during Game 2 of the 1977 World Series featuring the New York Yankees and Los Angeles Dodgers,
refers to the arson epidemic caused by the total economic collapse of the South Bronx during the 1970s. During the game, as ABC switched to a generic helicopter
shot of the exterior of Yankee Stadium, an uncontrolled fire could clearly be seen burning in the ravaged South Bronx surrounding the park, leading Cosell to
intone,`` There it is, ladies and gentlemen, the Bronx is burning.''
</item 2>

<item 3>
New York City
New York grew in importance as a trading port while under British rule in the early 1700s. It also became a center of slavery, with 42% of households holding
slaves by 1730, more than any other city other than Charleston, South Carolina. Most slaveholders held a few or several domestic slaves, but others hired them
out to work at labor. Slavery became integrally tied to New York's economy through the labor of slaves throughout the port, and the banks and shipping tied to
the South. Discovery of the African Burying Ground in the 1990s, during construction of a new federal courthouse near Foley Square, revealed that tens of
thousands of Africans had been buried in the area in the colonial years.
</item 3>

<item 4>
New York City
At the end of the Second Anglo-Dutch War, the English gained New Amsterdam (New York) in North America in exchange for Dutch control of Run, an Indonesian
island. Several intertribal wars among the Native Americans and some epidemics brought on by contact with the Europeans caused sizable population losses for the
Lenape between the years 1660 and 1670. By 1700, the Lenape population had diminished to 200.
</item 4>

<item 5>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 5>

<item 6>
Black people
By that time, the majority of black people in the United States were native-born, so the use of the term "African" became problematic. Though initially a source
of pride, many blacks feared that the use of African as an identity would be a hindrance to their fight for full citizenship in the US. They also felt that it
would give ammunition to those who were advocating repatriating black people back to Africa. In 1835, black leaders called upon Black Americans to remove the
title of "African" from their institutions and replace it with "Negro" or "Colored American". A few institutions chose to keep their historic names, such as the
African Methodist Episcopal Church. African Americans popularly used the terms "Negro" or "colored" for themselves until the late 1960s.
</item 6>

<item 7>
New York (state)
Both the Dutch and the British imported African slaves as laborers to the city and colony; New York had the second - highest population of slaves after
Charleston, South Carolina. Slavery was extensive in New York City and some agricultural areas. The state passed a law for the gradual abolition of slavery soon
after the Revolutionary War, but the last slave in New York was not freed until 1827.
</item 7>

<item 8>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 8>

<item 9>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 9>

<item 10>
The Bronx
Starting in the 1970s, the Bronx often symbolized violence, decay, and urban ruin. The wave of arson in the South Bronx in the 1960s and 1970s inspired the
observation that "The Bronx is burning": in 1974 it was the title of both a New York Times editorial and a BBC documentary film. The line entered the
pop-consciousness with Game Two of the 1977 World Series, when a fire broke out near Yankee Stadium as the team was playing the Los Angeles Dodgers. Numerous
fires had previously broken out in the Bronx prior to this fire. As the fire was captured on live television, announcer Howard Cosell is wrongly remembered to
have said something like, "There it is, ladies and gentlemen: the Bronx is burning". Historians of New York City frequently point to Cosell's remark as an
acknowledgement of both the city and the borough's decline. A new feature-length documentary film by Edwin Pagan called Bronx Burning is in production in 2006,
chronicling what led up to the numerous arson-for-insurance fraud fires of the 1970s in the borough.
</item 10>
=== END ITEM id=2b14431430c4704d ===

=== ITEM id=320c962393d8f174 ===
Gold sentences and facts:
Sentence 0: The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010 census.
  Fact 0.0: The City of Yuma is a Home Rule Municipality.
  Fact 0.1: The City of Yuma is the most populous city in Yuma County, Colorado, United States.
  Fact 0.2: The population of the City of Yuma was 3,524 at the 2010 census.
Sentence 1: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 1.0: The Tucson metro area is served by many local television stations.
  Fact 1.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 1.2: The Tucson DMA has 433,310 homes.
  Fact 1.3: The Tucson DMA's 433,310 homes are 0.39% of the total U.S.
  Fact 1.4: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 1.5: The major television networks serving Tucson are KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV), and KWBA 58 (The CW).
  Fact 1.6: KUAT-TV 6 is a PBS affiliate.
  Fact 1.7: KUAT-TV 6 is run by the University of Arizona.
  Fact 1.8: KUAS 27 is a sister station of KUAT-TV 6.
  Fact 1.9: KUAS 27 is run by the University of Arizona.
Sentence 2: Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix. It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
  Fact 2.0: Tucson is located 118 miles (190 km) southeast of Phoenix.
  Fact 2.1: Tucson is located 60 miles (97 km) north of the United States-Mexico border.
  Fact 2.2: The 2010 United States Census puts Tucson's population at 520,116.
  Fact 2.3: The 2010 United States Census puts the Tucson metropolitan area population at 980,263.
  Fact 2.4: In 2009, Tucson ranked as the 32nd largest city in the United States.
  Fact 2.5: In 2009, Tucson ranked as the 52nd largest metropolitan area in the United States.
  Fact 2.6: Tucson is a major city in the Arizona Sun Corridor.
  Fact 2.7: Tucson is the largest city in southern Arizona.
  Fact 2.8: Tucson is the second largest city in Arizona, after Phoenix.
  Fact 2.9: Tucson is the largest city in the area of the Gadsden Purchase.
  Fact 2.10: As of 2015, the Greater Tucson Metro area has exceeded a population of 1 million.
Sentence 3: The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch Library in downtown Yuma.
  Fact 3.0: The Yuma County Library District serves the population of Yuma County, Arizona.
  Fact 3.1: Today the library district consists of the nearly 80,000 square foot Main Library located in Yuma.
  Fact 3.2: The library district has branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll.
  Fact 3.3: The first Yuma Library was a Carnegie library.
  Fact 3.4: The first Yuma Library opened February 24, 1921.
  Fact 3.5: The first Yuma Library opened with 1,053 volumes.
  Fact 3.6: The first Yuma Library had seating for 20 persons.
  Fact 3.7: The Yuma Carnegie Library is located in Sunset Park.
  Fact 3.8: The Yuma Carnegie Library underwent several expansions and renovations over the years.
  Fact 3.9: The Yuma Carnegie Library underwent a $4.2 million renovation completed in 2009.
  Fact 3.10: The Yuma Carnegie Library still operates today as the Heritage Branch Library in downtown Yuma.

Retrieved items:
<item 1>
Tucson, Arizona
Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held
in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole
city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same
year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
</item 1>

<item 2>
Tucson, Arizona
Annual snowfall averages 0.7 in (1.8 cm). The most snow in one year was 7.2 in (18 cm) in 1987. The most snow in one month was 6.0 in (15 cm) in January 1898
and March 1922.
</item 2>

<item 3>
Tucson, Arizona
By 1900, 7,531 people lived in the city. The population increased gradually to 13,913 in 1910. At about this time, the U.S. Veterans Administration had begun
construction on the present Veterans Hospital. Many veterans who had been gassed in World War I and were in need of respiratory therapy began coming to Tucson
after the war, due to the clean dry air. Over the following years the city continued to grow, with the population increasing to 20,292 in 1920 and 36,818 in
1940. In 2006 the population of Pima County, in which Tucson is located, passed one million while the City of Tucson's population was 535,000.
</item 3>

<item 4>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 4>

<item 5>
Yuma, Colorado
The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010
census.
</item 5>

<item 6>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 6>

<item 7>
Yuma County Library District
The Yuma County Library District serves the population of Yuma County, Arizona. Today the library district consists of the nearly 80,000 square foot Main
Library located in Yuma as well as branches in downtown Yuma, the Foothills, Somerton, San Luis, Wellton, Dateland, and Roll. The first Yuma Library, a Carnegie
library, opened February 24, 1921 with 1,053 volumes and seating for 20 persons. Located in Sunset Park, the Yuma Carnegie Library underwent several expansions
and renovations over the years, including a $4.2 million renovation completed in 2009. The Yuma Carnegie library still operates today as the Heritage Branch
Library in downtown Yuma.
</item 7>

<item 8>
Tucson, Arizona
Tracks include Tucson Raceway Park and Rillito Downs. Tucson Raceway Park hosts NASCAR-sanctioned auto racing events and is one of only two asphalt short tracks
in Arizona. Rillito Downs is an in-town destination on weekends in January and February each year. This historic track held the first organized quarter horse
races in the world, and they are still racing there. The racetrack is threatened by development. The Moltacqua racetrack, was another historic horse racetrack
located on what is now Sabino Canyon Road and Vactor Ranch Trail, but it no longer exists.
</item 8>

<item 9>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 9>

<item 10>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 10>
=== END ITEM id=320c962393d8f174 ===

=== ITEM id=3e6bd91ecb94fdaf ===
Gold sentences and facts:
Sentence 0: Area code 404 of the North American Numbering Plan (NANP) identifies a numbering plan area (NPA) that covers Atlanta, Georgia and its closest suburbs, roughly the area encircled by Interstate 285. It is an enclave area code, completely surrounded by area code 770, which serves most of Atlanta's suburbs. Both 404 and 770 are overlaid by area codes 678 and 470.
  Fact 0.0: Area code 404 is part of the North American Numbering Plan (NANP).
  Fact 0.1: Area code 404 identifies a numbering plan area (NPA).
  Fact 0.2: The 404 numbering plan area covers Atlanta, Georgia and its closest suburbs.
  Fact 0.3: The 404 numbering plan area roughly covers the area encircled by Interstate 285.
  Fact 0.4: Area code 404 is an enclave area code.
  Fact 0.5: Area code 404 is completely surrounded by area code 770.
  Fact 0.6: Area code 770 serves most of Atlanta's suburbs.
  Fact 0.7: Area code 404 is overlaid by area codes 678 and 470.
  Fact 0.8: Area code 770 is overlaid by area codes 678 and 470.
Sentence 1: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 1.0: Fort Hill is also known as the John C. Calhoun Mansion and Library.
  Fact 1.1: Fort Hill is a National Historic Landmark.
  Fact 1.2: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 1.3: The house was the home of John C. Calhoun from 1825 to 1850.
  Fact 1.4: John C. Calhoun was a leading national politician of the period.
  Fact 1.5: The house is significant as the home of John C. Calhoun.
  Fact 1.6: The house is now a museum and library maintained in Calhoun's memory.
Sentence 2: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 2.0: Clemson University has 23,406 students.
  Fact 2.1: University of South Carolina has 34,618 students.
  Fact 2.2: Clemson University's location is Clemson.
  Fact 2.3: University of South Carolina's location is Columbia.
  Fact 2.4: Clemson University's school colors are Clemson Orange and Regalia.
  Fact 2.5: University of South Carolina's school colors are Garnet and Black.
  Fact 2.6: Clemson University's nickname is Tigers.
  Fact 2.7: University of South Carolina's nickname is Gamecocks.
  Fact 2.8: Clemson University's mascot is The Tiger and The Tiger Cub.
  Fact 2.9: University of South Carolina's mascot is Cocky.
  Fact 2.10: Clemson University has 5 national championships.
  Fact 2.11: University of South Carolina has 10 national championships.
Sentence 3: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 3.0: Kerry won the California primary in March's Super Tuesday.
  Fact 3.1: Kerry won the Connecticut primary in March's Super Tuesday.
  Fact 3.2: Kerry won the Georgia primary in March's Super Tuesday.
  Fact 3.3: Kerry won the Maryland primary in March's Super Tuesday.
  Fact 3.4: Kerry won the Massachusetts primary in March's Super Tuesday.
  Fact 3.5: Kerry won the New York primary in March's Super Tuesday.
  Fact 3.6: Kerry won the Ohio primary in March's Super Tuesday.
  Fact 3.7: Kerry won the Rhode Island primary in March's Super Tuesday.
  Fact 3.8: Kerry won the Minnesota caucuses in March's Super Tuesday.
  Fact 3.9: Dean had withdrawn from the race two weeks earlier.
  Fact 3.10: Dean won his home state of Vermont.
  Fact 3.11: Edwards finished only slightly behind Kerry in Georgia.
  Fact 3.12: Edwards failed to win a single state other than South Carolina.
  Fact 3.13: Edwards chose to withdraw from the presidential race.
  Fact 3.14: Sharpton withdrew from the presidential race a couple weeks later.
  Fact 3.15: Sharpton followed Edwards's withdrawal.
  Fact 3.16: Kuninch did not officially leave the race until July.

Retrieved items:
<item 1>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 1>

<item 2>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 2>

<item 3>
Wellington High School (Texas)
Wellington High School is a public high school located in the city of Wellington, Texas, in Collingsworth County, United States and classified as a 2A school by
the UIL. It is a part of the Wellington Independent School District located in south central Collingsworth County. In 2015, the school was rated "Met Standard"
by the Texas Education Agency.
</item 3>

<item 4>
Roxbury High Fort
Roxbury High Fort is a historic fort site on Beech Glen Street at Fort Avenue in the Roxbury neighborhood of Boston, Massachusetts. The site now contains a
small park and the Cochituate Standpipe, also known as Fort Hill Tower, built in 1869. The fort site was added to the National Register of Historic Places in
1973. The site inspired the name of the Fort Hill neighborhood which surrounds the area of the High Fort.
</item 4>

<item 5>
Penn State Nittany Lions football
Established in 1887, the Nittany Lions have achieved numerous on - field successes, the most notable of which include two consensus national championships (1982
and 1986), four Big Ten Conference Championships (in 1994, 2005, 2008, and 2016), and 48 appearances in college bowl games, with a postseason bowl record of 29
-- 17 -- 2. The team is also # 8 all - time in total - wins, one game behind Oklahoma and Alabama. The Nittany Lions play their home games at Beaver Stadium,
located on - campus in University Park, Pennsylvania. With an official seating capacity of 106,572, Beaver Stadium is the second - largest stadium in the
western hemisphere, behind only Michigan Stadium in Ann Arbor, Michigan. The team is currently coached by James Franklin.
</item 5>

<item 6>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
</item 6>

<item 7>
Finley Stadium
W. Max Finley Stadium (commonly called Finley Stadium) is the home stadium for the University of Tennessee at Chattanooga football team, UTC soccer, and
Chattanooga FC (NPSL), an amateur Division 4 soccer team. The stadium also hosts various high school sports and musical concerts. It is located in Chattanooga,
Tennessee, United States. The stadium, which opened in 1997, has a current capacity of 20,668, and hosted the NCAA Division I National Championship Game from
its opening season through 2009, after which the game moved to Pizza Hut Park in the Dallas suburb of Frisco, Texas.
</item 7>

<item 8>
Fort Davis, Texas
Fort Davis has the highest elevation above sea level of any county seat in Texas; the elevation is 5,050 feet.
</item 8>

<item 9>
2016 NCAA Division I Baseball Tournament
With each team winning a game in the championship series to force a winner - take - all Game 3, the tournament reached the maximum of 17 games for the first
time since 2003 when the finals expanded to best - of - three format (as opposed to a single, winner - take - all championship game). Coastal Carolina won the
deciding game, 4 - 3, becoming the first team since 1956 to win the title in its first CWS appearance. Coastal Carolina won six elimination games in NCAA
post-season play -- one in a Regional, three in the CWS double - elimination bracket, and two in the Championship Series. The runner - up, Arizona, won six
elimination games -- three in a Regional and three in the CWS double - elimination bracket, but lost their 7th, the last game of the Championship Series.
</item 9>

<item 10>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 10>

<item 11>
Ted Wright Stadium
Ted Wright Stadium is a 13,500-seat multi-purpose stadium in Savannah, Georgia. The facility is located on the campus of Savannah State University and is named
in honor of Theodore Wright who served as the Tiger's head football coach from 1947-1949.
</item 11>

<item 12>
Arkansas Razorbacks football
The Arkansas Razorbacks football program represents the University of Arkansas, located in Fayetteville, Arkansas, in the sport of American football. The
Razorbacks compete in the Football Bowl Subdivision (FBS) of the National Collegiate Athletic Association (NCAA) and the Western Division of the Southeastern
Conference (SEC). The program has 1 claimed national championship awarded by the Football Writers Association of America (FWAA) and Helms Athletic Foundation
(HAF) in 1964, 1 unclaimed national championship awarded by the Foundation for the Analysis of Competitions and Tournaments (FACT) in 1977, 13 conference
championships, 45 All - Americans, and an all - time record of 701 -- 475 -- 40. The Razorbacks are the 23rd - ranked team in college football history by total
number of wins. Home games are played at locations on or near the two largest campuses of the University of Arkansas System: Donald W. Reynolds Razorback
Stadium in Fayetteville, and War Memorial Stadium in Little Rock.
</item 12>

<item 13>
Lincoln Financial Field
Lincoln Financial Field is the home stadium of the National Football League's champions Philadelphia Eagles and the Temple Owls football team of Temple
University. It has a seating capacity of 69,176. It is located in South Philadelphia on Pattison Avenue between 11th and South Darien streets, also alongside I
- 95 as part of the South Philadelphia Sports Complex. Many locals refer to the stadium simply as ``The Linc ''.
</item 13>

<item 14>
Del Campo High School
Del Campo High School Location Fair Oaks, California Information Type Public high school Established 1963 School district San Juan Unified School District
Principal Josh Gumacal Grades 9 to 12 Enrollment 1,803 (2014 - 15) Campus Suburban Color (s) Blue & Gold Team name Cougars Rivals Casa Roble High School, Bella
Vista High School Newspaper Roar Website Del Campo High School Online
</item 14>

<item 15>
Glade Hill, Virginia
Glade Hill (also known as Gladehill) is an unincorporated community in Franklin County, Virginia, United States. Glade Hill is located on Virginia State Route
40 east of Rocky Mount. Glade Hill has a post office with ZIP code 24092, which opened on April 1, 1837.
</item 15>

<item 16>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 16>

<item 17>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 17>

<item 18>
Frank Boyden
Frank Boyden attended Amherst College, and graduated with the class of 1902. Soon after graduation Boyden secured a position as headmaster of Deerfield Academy,
at that time a public school, largely financed by the town of Deerfield, with an enrollment of fourteen boys and girls. Boyden's style of leadership was
characterized by strong personal relations with the boys, largely built through competitive sports teams. His mentorship of students became the characteristic
elan of the school. Boyden kept his desk in the hallway of the Main Building so as to keep the pulse of the school. As headmaster, he became known for taking in
students who had been expelled from other schools. Boyden, who had seen his work at the school as a steppingstone to law school, remained the school's
headmaster for sixty-six years. Through the years Deerfield joined the ranks of elite private schools such as Exeter and Andover.
</item 18>

<item 19>
Franklinton Elementary School (North Carolina)
Franklinton Elementary School is a public school for primary education located in Franklinton, North Carolina, United States. The multi-building complex was
originally known as B.F. Person-Albion High School, which had educated African-American students, before schools were fully integrated in 1969. This school
currently serves pre-kindergarten through 5th grade for students residing in the Franklinton area.
</item 19>

<item 20>
Doe Hill, Virginia
Doe Hill is an unincorporated community in Highland County, Virginia, United States. Doe Hill is located southwest of the border with West Virginia on State
Route 654. Doe Hill has a post office with ZIP code 24433. The community was named for the great number of does that could be seen in the nearby hills in
earlier times.
</item 20>
=== END ITEM id=3e6bd91ecb94fdaf ===
