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

=== ITEM id=c23dc47670a0f4bb ===
Gold sentences and facts:
Sentence 0: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 0.0: Martin Luther's polemics against his Roman Catholic opponents over issues concerning Mary and the saints were harsh.
  Fact 0.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils despite his polemics.
  Fact 0.2: Theologians appear to agree that Luther adhered to the dogmas of the church concerning Mary.
  Fact 0.3: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 0.4: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 0.5: Special attention is given to the assertion that Luther, some three hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view.
  Fact 0.6: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 0.7: The Immaculate Conception was undefined in the Church at the time of Luther's later years.
  Fact 0.8: Others maintain that Luther maintained the sinlessness of Mary throughout her life.
  Fact 0.9: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 0.10: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 0.11: Luther later stopped celebrating the feast of the Assumption of Mary.
  Fact 0.12: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 0.13: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 0.14: Luther's views on the veneration of Mary are intimately linked to his Christocentric theology and its consequences for liturgy and piety.
  Fact 0.15: Luther, while revering Mary, came to criticize the 'Papists' for blurring the line between high admiration of the grace of God wherever it is seen in a human being and religious service given to another creature.
  Fact 0.16: Luther considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 0.17: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death.
Sentence 1: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 1.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 1.1: Neighboring districts of Wittenberg are (from west clockwise) Anhalt-Bitterfeld.
  Fact 1.2: The district-free city of Dessau-Roßlau neighbors Wittenberg.
  Fact 1.3: The districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg neighbor Wittenberg.
  Fact 1.4: The district of Nordsachsen in the Free State of Saxony neighbors Wittenberg.
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There were significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 2.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.2: Luther began by criticising the sale of indulgences.
  Fact 2.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.5: The Protestant Reformation incorporated doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.6: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.7: The core motivation behind these doctrinal changes was theological.
  Fact 2.8: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 2.9: Another factor in the Reformation was the Western Schism, which eroded loyalty to the Papacy.
  Fact 2.10: Another factor in the Reformation was the perceived corruption of the Roman Curia.
  Fact 2.11: Another factor in the Reformation was the impact of humanism.
  Fact 2.12: Another factor in the Reformation was the new learning of the Renaissance that questioned much traditional thought.
Sentence 3: Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
  Fact 3.0: Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church.
  Fact 3.1: Jesus Y. Varela became the Bishop Emeritus of the Roman Catholic Diocese of Sorsogon on his retirement on April 16, 2003.
  Fact 3.2: Jesus Y. Varela was appointed bishop of Sorsogon on November 27, 1980.
  Fact 3.3: Prior to becoming bishop of Sorsogon, Jesus Y. Varela served as the first ever sitting Bishop of the then Diocese of Ozamiz.
  Fact 3.4: Jesus Y. Varela served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga.
  Fact 3.5: Jesus Y. Varela served as titular Bishop of Tatilti.

Retrieved items:
<item 1>
Mary, mother of Jesus
The Virgin birth of Jesus was an almost universally held belief among Christians from the 2nd until the 19th century. It is included in the two most widely used
Christian creeds, which state that Jesus "was incarnate of the Holy Spirit and the Virgin Mary" (the Nicene Creed in what is now its familiar form) and the
Apostles' Creed. The Gospel of Matthew describes Mary as a virgin who fulfilled the prophecy of Isaiah 7:14, mistranslating the Hebrew word alma ("young woman")
in Isaiah 7:14 as "virgin", though.[citation needed] The authors of the Gospels of Matthew and Luke consider Jesus' conception not the result of intercourse and
assert that Mary had "no relations with man" before Jesus' birth.[Mt 1:18] [Mt 1:25] [Lk 1:34] This alludes to the belief that Mary conceived Jesus through the
action of God the Holy Spirit, and not through intercourse with Joseph or anyone else.
</item 1>

<item 2>
Presbyterianism
The biggest Presbyterian church is the National Presbyterian Church in Mexico (Iglesia Nacional Presbiteriana de México), which has around 2,500,000 members and
associates and 3000 congregations, but there are other small denominations like the Associate Reformed Presbyterian Church in Mexico which was founded in 1875
by the Associate Reformed Church in North America. The Independent Presbyterian Church and the Presbyterian Reformed Church in Mexico, the National Conservative
Presbyterian Church in Mexico are existing churches in the Reformed tradition.
</item 2>

<item 3>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 3>

<item 4>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 4>

<item 5>
Mission San Francisco de Asís
Mission San Francisco de Asís, or Mission Dolores, is the oldest surviving structure in San Francisco and the sixth religious settlement established as part of
the California chain of missions. The Mission was founded on October 9, 1776, by Lieutenant José Joaquin Moraga and Francisco Palóu (a companion of Junípero
Serra), both members of the de Anza Expedition, which had been charged with bringing Spanish settlers to Alta (upper) California, and evangelizing the local
Natives, the Ohlone. Some of the Mission's buildings have been turned into business including a print shop, and several saloons.
</item 5>

<item 6>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 6>

<item 7>
Marian reforms
The Marian reforms of 107 BC were a group of military reforms initiated by Gaius Marius, a statesman and general of the Roman Republic.
</item 7>

<item 8>
Battle of María
The Battle of María (15 June 1809) saw a small Spanish army led by Joaquín Blake y Joyes face an Imperial French corps under Louis Gabriel Suchet. After an
inconclusive contest earlier in the day, Suchet's cavalry made a decisive charge that resulted in a French victory. Though the Spanish right wing was crushed,
the rest of Blake's army got away in fairly good order after abandoning most of its artillery. María de Huerva is located southwest of Zaragoza, Spain. The
action occurred during the Peninsular War which was part of the larger struggle known as the Napoleonic Wars.
</item 8>

<item 9>
Larry Alcala
He was born on August 18, 1926 to Ernesto Alcala and Elpidia Zarate in Daraga, Albay. Through a scholarship from Manila Times granted by the publisher Ramón
Roces, he obtained a degree of Bachelor of Fine Arts in Painting at the University of the Philippines (UP) in 1950. He became a professor at the same university
from 1951 to 1981. He also received the Australian Cultural Award accompanied by a travel study grant in 1975.
</item 9>

<item 10>
Rebellion of the Alpujarras (1499–1501)
The Rebellion of the Alpujarras (1499–1501) was a series of uprisings by the Muslim population of the Kingdom of Granada, Crown of Castile (formerly, the
Emirate of Granada) against their Catholic rulers. They began in 1499 in the city of Granada in response to mass forced conversion of the Muslim population to
the Catholic faith, which were perceived as violations of the 1491 Treaty of Granada. The uprising in the city quickly died down, but it was followed by more
serious revolts in the nearby mountainous area of the Alpujarras. The Catholic forces, on some occasions led personally by King Ferdinand, succeeded in
suppressing the revolts and inflicted severe punishment on the Muslim population.
</item 10>

<item 11>
Mission San Juan Capistrano
Mission San Juan Capistrano Mission San Juan Capistrano Location in California Mission San Juan Capistrano (the US) Show map of California Show map of the US
Show all Location 26801 Ortega Hwy.
</item 11>

<item 12>
Anthony of Padua
Saint Anthony of Padua (Portuguese: Santo António de Lisboa), born Fernando Martins de Bulhões (15 August 1195 -- 13 June 1231), also known as Anthony of
Lisbon, was a Portuguese Catholic priest and friar of the Franciscan Order. He was born and raised by a wealthy family in Lisbon, Portugal, and died in Padua,
Italy. Noted by his contemporaries for his powerful preaching, expert knowledge of scripture, and undying love and devotion to the poor and the sick, he was one
of the most quickly canonized saints in church history. He was proclaimed a Doctor of the Church on 16 January 1946. He is also the patron saint of lost things.
</item 12>

<item 13>
Bella Vista High School
Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California
Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in
Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18,
2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the
school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
</item 13>

<item 14>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 14>

<item 15>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 15>

<item 16>
First Battle of Mesilla
Following the secession of Texas in February 1861 and its joining the Confederacy, a battalion of the 2nd Texas Mounted Rifles under Lieutenant Colonel John R.
Baylor was sent to occupy the series of forts along the western Texas frontier which had been abandoned by the Union Army. Baylor's orders from the Department
of Texas commander, Colonel Earl Van Dorn, allowed him to advance into New Mexico in order to attack the Union forts along the Rio Grande if he thought the
situation called for such measures. Convinced that the Union force at Fort Fillmore would soon attack, Baylor decided to take the initiative and launch an
attack of his own.
</item 16>

<item 17>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 17>

<item 18>
Daraga Church
Nuestra Señora de la Porteria Parish Church (also "Our Lady of the Gate Parish Church"), commonly known as Daraga Church, is a Roman Catholic Church in the
municipality of Daraga, Albay, Philippines under the jurisdiction of the Roman Catholic Diocese of Legazpi. The church was built by the Franciscans in 1772
under the patronage of the Our Lady of the Gate. Certain church sections were declared as a National Cultural Treasure of the Philippines in 2007.
</item 18>

<item 19>
Crucifixion (Titian)
The Crucifixion is a life sized painting by the Venetian artist Titian, completed in 1558 and presently hanging in the sanctuary of the church of San Domenico,
Ancona. Jesus Christ is shown crucified, with Saint Mary and Saint John standing either side of the cross in the "Stabat Mater" tradition. The kneeling figure
is of Saint Dominic. The canvas was completed during Titian's fifth decade of painting, and is one of the works marking a shift toward his extensive exploration
of tragedy and human suffering.
</item 19>

<item 20>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 20>

<item 21>
El Valle del Espíritu Santo
El Valle del Espíritu Santo is a village near Porlamar, in the Nueva Esparta state of Venezuela. Founded as the capital of the island in 1529, El Valle del
Espíritu Santo is just north of Porlamar. It is the birth town of Santiago Mariño and his sister, Concepción Mariño, as well as where the patron of the island,
the Virgin of El Valle appeared. In the village there is a has a pink-and-white church (see below) honoring the Virgen del Valle. Visitors go to the village all
year-round, but especially on her feast day in early September.
</item 21>

<item 22>
Mariánská Týnice
Mariánská Týnice is a former pilgrimage destination in Bohemia, now the Czech Republic, with the Baroque Church of the Annunciation and the Cistercian Provost
Office built by Jan Santini Aichel in the 18th century.
</item 22>

<item 23>
Modelo Brewery
Modelo Brewery designed by the Cuban architect, Enrique Luis Varela, was built in 1948 for Compañia Ron Bacardi S.A.. Its address is Corner of Carretera Central
(at the corner of 52), Cotorro, Havana, Cuba. This industrial building marries the monumental proportions that are typical of Varela's works (such as Revolution
Square in Havana), with the energy of flow of a modern approach. The corner is smartly resolved as a cylinder that becomes a hinge between the two facades. One
side is dotted with small, reiterated windows and the other almost blank, marked by horizontal bands reminiscent of streamlined architecture.
</item 23>

<item 24>
Cathedral Basilica of Lima
The Basilica Cathedral of Lima, otherwise Lima Cathedral, is a Roman Catholic cathedral located in the Plaza Mayor of downtown Lima, Peru.  Construction began
in 1535, and the building has undergone many reconstructions and transformations since. It retains its colonial structure and facade. It is dedicated to St
John, Apostle and Evangelist.
</item 24>

<item 25>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 25>

<item 26>
Mission San Carlos Borromeo de Carmelo
Mission San Carlos Borromeo de Carmelo The façade of the capilla (chapel) at Mission San Carlos Borromeo de Carmelo. Location in the Monterey Peninsula Location
3080 Rio Rd. Carmel - by - the - Sea, California, 93923 Coordinates 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861
Coordinates: 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861 Name as founded La Misión San Carlos Borromeo del Río
Carmelo English translation The Mission of Saint Charles Borromeo of the Carmel River Patron Saint Charles Borromeo Nickname (s) ``Father of the Alta California
Missions ''Founding date June 3,
</item 26>

<item 27>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 27>

<item 28>
Mission San Juan Capistrano (Texas)
Mission San Juan Capistrano (originally christened in 1716 as "La Misión San José de los Nazonis" and located in East Texas) was founded in 1731 by Spanish
Catholics of the Franciscan Order, on the eastern banks of the San Antonio River in present-day San Antonio, Texas. The new settlement (part of a chain of
Spanish missions) was named for a 15th-century theologian and warrior priest who resided in the Abruzzo region of Italy. The mission San Juan was named after
Saint John of Capestrano.
</item 28>

<item 29>
Santa Cruz de Moya
Santa Cruz de Moya is a municipality located in the province of Cuenca, Castile-La Mancha, Spain. According to the 2004 census (INE), the municipality has a
population of 423 inhabitants.
</item 29>

<item 30>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 30>

<item 31>
Protestantism
A noteworthy development in 20th-century Protestant Christianity was the rise of the modern Pentecostal movement. Sprung from Methodist and Wesleyan roots, it
arose out of meetings at an urban mission on Azusa Street in Los Angeles. From there it spread around the world, carried by those who experienced what they
believed to be miraculous moves of God there. These Pentecost-like manifestations have steadily been in evidence throughout the history, such as seen in the two
Great Awakenings. Pentecostalism, which in turn birthed the Charismatic movement within already established denominations, continues to be an important force in
Western Christianity.
</item 31>

<item 32>
The Martyrdom of Saint Lawrence (Titian)
The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned
a second version in 1567 for the basilica at El Escorial.
</item 32>

<item 33>
Martyrs' Shrine
The Martyrs' Shrine is a Roman Catholic church in Midland, Ontario, Canada, which is consecrated to the memory of the Canadian Martyrs, six Jesuit Martyrs and
two lay persons from the mission of Sainte-Marie among the Hurons. It is one of nine national shrines in Canada, including, among others, St. Joseph's Oratory
in Montreal and the Basilica of Sainte-Anne-de-Beaupré.
</item 33>

<item 34>
Alatri Cathedral
Alatri Cathedral, otherwise the Basilica of Saint Paul (; "Basilica concattedrale di San Paolo apostolo"), is a Roman Catholic cathedral in Alatri, Lazio,
Italy, dedicated to Saint Paul. It was formerly the cathedral of the Diocese of Alatri. Since 30 September 1986 it has been a co-cathedral of the Diocese of
Anagni-Alatri. Pope Pius XII declared it a basilica minor on 10 September 1950.
</item 34>

<item 35>
Francisco de Eliza
Francisco de Eliza y Reventa (1759 – February 19, 1825) was a Spanish naval officer, navigator, and explorer. He is remembered mainly for his work in the
Pacific Northwest. He was the commandant of the Spanish post in Nootka Sound on Vancouver Island, and led or dispatched several exploration voyages in the
region, including the Strait of Juan de Fuca and the Strait of Georgia.
</item 35>

<item 36>
Aldealengua de Santa María
Aldealengua de Santa María is a municipality located in the province of Segovia, Castile and León, Spain. According to the 2004 census (INE), the municipality
has a population of 78 inhabitants.
</item 36>

<item 37>
San Clemente, Chile
San Clemente is a city and commune administered by the municipality of San Clemente, located in the Talca Province of Chile's Maule Region.
</item 37>

<item 38>
Pope Paul VI
He saw himself as a humble servant for a suffering humanity and demanded significant changes of the rich in North America and Europe in favour of the poor in
the Third World. His positions on birth control, promulgated most famously in the 1968 encyclical Humanae vitae, and other political issues, were often
controversial, especially in Western Europe and North America.
</item 38>

<item 39>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 39>

<item 40>
María Dolores Ortega Tzitzihua
María Dolores Lucía Ortega Tzitzihua (born 15 September 1956) is a Mexican politician from the Institutional Revolutionary Party. In 2009 he served as Deputy of
the LX Legislature of the Mexican Congress representing Veracruz.
</item 40>

<item 41>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 41>

<item 42>
Spiritual Exercises of Ignatius of Loyola
The Spiritual Exercises of Ignatius of Loyola (Latin original: "Exercitia spiritualia"), composed 1522–1524, are a set of Christian meditations, contemplations,
and prayers written by Saint Ignatius of Loyola, a 16th-century Spanish priest, theologian, and founder of the Society of Jesus (Jesuits). Divided into four
thematic "weeks" of variable length, they are designed to be carried out over a period of 28 to 30 days. They were composed with the intention of helping
participants in religious retreats to discern the will of God in their lives, leading to a personal commitment to follow Jesus whatever the cost. Their
underlying theology has been found agreeable to other Christian denominations who make use of them and also for addressing problems facing society in the 21st
century.
</item 42>

<item 43>
Family Rosary Crusade (TV program)
The Family Rosary Crusade is a multi-media based ministry in the Philippines. In the 1950s, Reverend Father Fr. Patrick Peyton, CSC came to the Philippines upon
the invitation of the Dominican Fathers, or Order of Preachers, to conduct and speak on his worldwide efforts to promote the praying of the Family Rosary all
over the world. Father Peyton was warmly welcomed in the Philippines and from thereon, his mission has grown and expanded all over the country. Father Peyton
died in 1992, but his mission in the Philippines continues to date with programs airing in various radio and television networks.
</item 43>

<item 44>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 44>

<item 45>
José Enrique Varela
José Enrique Varela Iglesias, 1st Marquis of San Fernando de Varela (April 17, 1891 – March 24, 1951) was a Spanish military officer noted for his role as a
Nationalist commander in the Spanish Civil War.
</item 45>

<item 46>
Jakob Rem
Jakob Rem (June 1546 - 12 October 1618) was an Austrian member of the Society of Jesus, a Catholic evangelical organization, and an early member of the
Congregation of Marian Fathers. He introduced the phrase "Mater admirablis" into the litany.
</item 46>

<item 47>
Crucifixion of Jesus
Calvary as an English name for the place is derived from the Latin word for skull (calvaria), which is used in the Vulgate translation of "place of a skull",
the explanation given in all four Gospels of the Aramaic word Gûlgaltâ which was the name of the place where Jesus was crucified. The text does not indicate why
it was so designated, but several theories have been put forward. One is that as a place of public execution, Calvary may have been strewn with the skulls of
abandoned victims (which would be contrary to Jewish burial traditions, but not Roman). Another is that Calvary is named after a nearby cemetery (which is
consistent with both of the proposed modern sites). A third is that the name was derived from the physical contour, which would be more consistent with the
singular use of the word, i.e., the place of "a skull". While often referred to as "Mount Calvary", it was more likely a small hill or rocky knoll.
</item 47>

<item 48>
Santa Monica, California
Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the
area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two
different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast
day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were
reminiscent of the tears that Saint Monica shed over her son's early impiety.
</item 48>

<item 49>
Monastery of Aguas Vivas
The Monastery of Santa María de Aguas Vivas, located in the municipality of Carcaixent (Valencia), Spain, is a religious building dating back to the 13th
century.
</item 49>

<item 50>
Santiago de Cassurrães e Póvoa de Cervães
Santiago de Cassurrães e Póvoa de Cervães is a civil parish in the municipality of Mangualde, Portugal. It was formed in 2013 by the merger of the former
parishes Santiago de Cassurrães and Póvoa de Cervães. The population in 2011 was 1,414, in an area of 30.03 km².
</item 50>

<item 51>
San Miguel de Allende
San Miguel de Allende (Spanish pronunciation: (san mi'ɣel de a'ʎende)) is a city and municipality located in the far eastern part of the state of Guanajuato in
central Mexico. It is part of the macroregion of Bajío. It is 274 km (170 mi) from Mexico City, 86 km (53 mi) from Queretaro, and 97 km (60 mi) from the state
capital of Guanajuato. Historically, the town is important as being the birthplace of Mexican General Ignacio Allende, whose surname was added to the town's
name in 1826, as well as the first municipality declared independent of Spanish rule by the nascent insurgent army during the Mexican War of Independence. San
Miguel de Allende was also a critical epicenter during the historic Chichimeca War (1540 - 1590) where the Chichimeca Confederation defeated the Spanish Empire
in the initial colonization war. Today, the town is a proclaimed World Heritage Site, attracting thousands of tourists and new residents from abroad every year.
</item 51>

<item 52>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 52>

<item 53>
Roman Catholic Diocese of San Luis
The Roman Catholic Diocese of San Luis, is located in the city of San Luis, capital city of San Luis Province in the Cuyo region of Argentina.
</item 53>

<item 54>
Bacarra Church
Bacarra Church is a Roman Catholic church located in the municipality of Bacarra, Ilocos Norte, Philippines under the jurisdiction of the Roman Catholic Diocese
of Laoag. The church was founded by the Augustinians, who dedicated it to St. Andrew.
</item 54>

<item 55>
Battle of Ponta Delgada
The naval Battle of Ponta Delgada, "Battle of São Miguel" or specifically the "Battle of Vila Franca do Campo" took place on 26 July 1582, off the coast of the
island of São Miguel in the Portuguese archipelago of the Azores, during the War of the Portuguese Succession. A combined corsair expedition, mainly French (an
Anglo-French fleet with Portuguese forces included), sailed against a Spanish naval force made up of Portuguese and Castilian ships, to preserve control of the
Azores under pretender António, Prior of Crato and to defend the islands from incorporation into the Iberian Union—the largest French force sent overseas before
the age of Louis XIV.
</item 55>

<item 56>
Sanjiang Church
Sanjiang Church (三江基督教堂) was a Christian church located in Yongjia County, near Wenzhou, in Zhejiang Province, China. The church was completed in December 2013.
The city of Wenzhou is a port city believed to have China's largest Christian community. Local Christians claim as many as 15 percent of the residents
Christians with the majority being Protestant. British missionary George Stott had set up churches in this area towards the end of the 19th century.
</item 56>

<item 57>
Devil's Slide (California)
Devil's Slide is a coastal promontory in California, United States. It lies on the San Mateo County coast between Pacifica and Montara.
</item 57>

<item 58>
Santa Maria in Porto Altarpiece
The Santa Maria in Porto Altarpiece is a painting by the Italian Renaissance painter Ercole de' Roberti, executed in 1479-1481 and housed in the Pinacoteca di
Brera, Milan, northern Italy.
</item 58>

<item 59>
Mission Nuestra Señora de la Soledad
Mission Nuestra Señora de la Soledad, known colloquially as the Soledad Mission or Mission Soledad, is a Spanish mission located near the present - day town of
Soledad, California. The mission was founded by the Franciscan order on October 9, 1791 to convert the Native Americans living in the area to Catholicism. It
was the thirteenth of California's Spanish missions, and is named for Mary, Our Lady of Solitude. The town of Soledad is named for the mission.
</item 59>

<item 60>
Alcuéscar
Alcuéscar is a municipality located in the province of Cáceres, Extremadura, Spain. The town is on the Silver Route (the Via de la Plata) branch of the Camino
de Santiago, the pilgrimage trail to the burial place of St. James the Apostle.
</item 60>

<item 61>
Balbina of Rome
Saint Balbina (), sometimes called Balbina of Rome and Balbina the Virgin is venerated as a virgin martyr and saint of the Roman Catholic Church.
</item 61>

<item 62>
Refugio (SITEUR)
Refugio is a station on line 1 of the Guadalajara light rail system in the Guadalajara Metropolitan Area, Mexico. The station is located just north of the
Parish Church of Our Lady of Refuge (La Parroquia de Nuestra Señora del Refugio) on Del Federalismo between Joaquín Angulo and Herrera y Cairo streets in the
city centre.
</item 62>

<item 63>
Roman Catholic Archdiocese of Washington
Archdiocese of Washington Archidioecesis Vashingtonensis Location Country United States Territory District of Columbia plus counties of Montgomery, Prince
George's, St. Mary's, Calvert, and Charles in Maryland Ecclesiastical province Washington Statistics Area 2,104 sq mi (5,450 km) Population - Total - Catholics
(as of 2014) 2,867,377 630,823 (22.0%) Parishes 139 Information Denomination Roman Catholic Rite Roman Rite Established November 15, 1947 (70 years ago)
Cathedral Cathedral of St. Matthew the Apostle Patron saint St. Matthew Current leadership Pope Francis Metropolital Archbishop Cardinal Donald Wuerl Auxiliary
Bishops Mario E. Dorsonville Roy Edward Campbell Emeritus Bishops Theodore Edgar Cardinal McCarrick Francisco González Valer Website www.adw.org
</item 63>

<item 64>
Genoveva Torres Morales
Saint Genoveva Torres Morales (3 January 1870 – 5 January 1956) was a Spanish Roman Catholic nun who established her own congregation known as the Daughters of
the Sacred Heart of Jesus and of the Holy Angels. She wanted her new congregation to focus on the care of all women. During her life and after her death, she
was referred to as an "Angel of Solitude".
</item 64>

<item 65>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 65>

<item 66>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 66>

<item 67>
Mexico City
The politics pursued by the administrations of heads of government in Mexico City since the second half of the 20th century have usually been more liberal than
those of the rest of the country, whether with the support of the federal government—as was the case with the approval of several comprehensive environmental
laws in the 1980s—or through laws recently approved by the Legislative Assembly. In April of the same year, the Legislative Assembly expanded provisions on
abortions, becoming the first federal entity to expand abortion in Mexico beyond cases of rape and economic reasons, to permit it regardless of the reason
should the mother request it before the twelfth week of pregnancy. In December 2009, the Federal District became the first city in Latin America, and one of
very few in the world, to legalize same-sex marriage.
</item 67>

<item 68>
Campestre do Menino Deus
Campestre do Menino Deus ("Campestral of Child God") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in north Santa Maria.
</item 68>

<item 69>
Maria Carrillo High School
Maria Carrillo High School is a public high school located in Santa Rosa, California, United States. It is managed by the Santa Rosa City Schools district. It
opened in 1996 and is located in the Rincon Valley neighborhood of Santa Rosa.
</item 69>

<item 70>
Holy Name Cathedral (Steubenville, Ohio)
Holy Name Cathedral is a Catholic cathedral in Steubenville, Ohio, United States. It is the seat of the Diocese of Steubenville.
</item 70>

<item 71>
Basilica del Santo Niño
The Basílica Minore del Santo Niño de Cebú (Minor Basilica of the Holy Child of Cebú) commonly known as the Santo Niño Basilica, is a minor basilica in Cebu
City in the Philippines that was founded in the 1565 by Fray Andrés de Urdaneta, O.S.A. and Fray Diego de Herrera, O.S.A.. The oldest Roman Catholic church in
the country, it is built on the spot where the image of the Santo Niño de Cebú was found during the expedition of Miguel López de Legazpi. The icon, a statuette
of the Child Jesus, is the same one presented by Ferdinand Magellan to the chief consort of Rajah Humabon upon the royal couple's christening on April 14, 1521.
It was found by a soldier named Juan de Camuz forty years later, preserved in a wooden box, after Legazpi had razed a local village. When Pope Paul VI made the
church a basilica in 1965, he declared it to be "the symbol of the birth and growth of Christianity in the Philippines."
</item 71>

<item 72>
Monastery of la Murta
The Monastery of Santa Maria de la Murta is a former monastery of the order of the Hieronymites located in the Valley of La Murta in Alzira (Valencia), Spain.
</item 72>

<item 73>
Foligno Cathedral
Foligno Cathedral () is a Roman Catholic cathedral situated on the Piazza della Repubblica in the center of Foligno, Italy. The cathedral, built on the site of
an earlier basilica, is dedicated to the patron saint of the city, the martyr Felician of Foligno (San Feliciano), who was buried here in 251 AD. It is the seat
of the Bishop of Foligno.
</item 73>

<item 74>
Francisco H. Vázquez
Francisco H. Vázquez (born June 11, 1949 in Guadalajara, Jalisco, Mexico) is a Mexican-American scholar and public intellectual. Vázquez is currently a tenured
professor of the history of ideas and director of the Hutchins Institute for Public Policy Studies and Community Action at the nationally known Hutchins School
of Liberal Studies at Sonoma State University. He is also the director of the Hutchins Institute for Public Policy Studies and Community Action. He co-authored
the prominent book "Latino/a Thought: Culture, Politics, and Society", (Rowman & Littlefield) with University of California Irvine professor Rodolfo D. Torres
in 2003. A second edition by Vázquez alone was issued on December 2008.
</item 74>

<item 75>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 75>

<item 76>
Mission San Luis Obispo de Tolosa
Father Serra sent an expedition down south to San Luis Obispo to start building the mission. On September 1, 1772, a cross was erected near San Luis Obispo
Creek and Father Junípero Serra celebrated the first mass, marking the site as the destination for yet another mission. However, briefly following the first
mass, Father Junípero Serra returned to San Diego and left the responsibility of the mission's construction to Father Jose Cavaller. Father Cavaller, five
soldiers, and two neophytes began building what is now Mission San Luis Obispo de Tolosa. Father Cavaller received help in the building of the Mission from the
local friendly tribe, the Chumash Indians. The Chumash helped construct palisades, which would serve as temporary buildings for the Mission. However, due to
several Indian tribes which were determined to get rid of European settlers, they set these buildings ablaze. Because of this, Father Cavaller was forced to
rebuild the buildings using adobe and tile structures.
</item 76>

<item 77>
Iglesia Maradoniana
The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they
believe to be the best player of all time.
</item 77>

<item 78>
Mary, mother of Jesus
In the 19th century, a house near Ephesus in Turkey was found, based on the visions of Anne Catherine Emmerich, an Augustinian nun in Germany. It has since been
visited as the House of the Virgin Mary by Roman Catholic pilgrims who consider it the place where Mary lived until her assumption. The Gospel of John states
that Mary went to live with the Disciple whom Jesus loved,[Jn 19:27] identified as John the Evangelist.[citation needed] Irenaeus and Eusebius of Caesarea wrote
in their histories that John later went to Ephesus, which may provide the basis for the early belief that Mary also lived in Ephesus with John.
</item 78>

<item 79>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 79>

<item 80>
Julio Terrazas Sandoval
Julio Terrazas Sandoval (March 7, 1936 – December 9, 2015) was a Cardinal Priest and Archbishop Emeritus of the Roman Catholic Archdiocese of Santa Cruz de la
Sierra in the Roman Catholic Church.
</item 80>

<item 81>
Santa Marta de Magasca
Santa Marta de Magasca is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2006 census (INE), the municipality has a
population of 252 inhabitants.
</item 81>

<item 82>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 82>

<item 83>
Battle of Alto de los Godos
The Battle of Alto de los Godos was a battle that took place on 25 May 1813 in Maturín, Venezuela, in the Spanish colonial Viceroyalty of New Granada. It
resulted in a patriot victory against the forces of Spanish general Domingo de Monteverde.
</item 83>

<item 84>
São Pedro de Alva e São Paio do Mondego
São Pedro de Alva e São Paio do Mondego is a civil parish in the municipality of Penacova, Portugal. It was formed in 2013 by the merger of the former parishes
São Pedro de Alva and São Paio do Mondego. The population in 2011 was 1,818, in an area of 37.94 km².
</item 84>

<item 85>
Tancredo Neves, Santa Maria
Tancredo Neves ("Tancredo Neves - Brazilian President") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in west Santa Maria.
</item 85>

<item 86>
Pope Paul VI
In December 2013, Vatican officials approved a supposed miracle that was attributed to the intercession of the late pontiff which was the curing of an unborn
child in California, U.S.A in the 1990s. It was expected that Pope Francis would approve the miracle in the near future, thus, warranting the beatification of
the late pontiff. In February 2014, it was reported that the consulting Vatican theologians to the Congregation for the Causes of Saints recognized the miracle
attributed to the late pontiff.
</item 86>

<item 87>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 87>

<item 88>
Monastery of the Virgins
The Monastery of the Virgins is a structure uncovered during Benjamin Mazar's excavations south of Jerusalem's Temple Mount. The large number of Christian
religious finds from the site have prompted its identification with a monastery described by a pilgrim, Theodosius the archdeacon, in his "De Situ Terrae
Sanctae", a work of the early 6th century. The building was constructed in the 4th century on the remains of an earlier Herodian building identified with the
Second Temple courthouse, and was destroyed during the Persian sack of Jerusalem in 614.
</item 88>

<item 89>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 89>

<item 90>
Mary, mother of Jesus
Ephesus is a cultic centre of Mary, the site of the first Church dedicated to her and the rumoured place of her death. Ephesus was previously a centre for
worship of Artemis a virgin goddess. The Temple of Artemis at Ephesus being regarded as one of the Seven Wonders of the Ancient World The cult of Mary was
furthered by Queen Theodora in the 6th Century. According to William E. Phipps, in the book Survivals of Roman Religion "Gordon Laing argues convincingly that
the worship of Artemis as both virgin and mother at the grand Ephesian temple contributed to the veneration of Mary."
</item 90>

<item 91>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 91>

<item 92>
Spanish missions in California
The Spanish missions in California comprise a series of 21 religious outposts or missions established between 1769 and 1833 in today's U.S. State of California.
Founded by Catholic priests of the Franciscan order to evangelize the Native Americans, the missions led to the creation of the New Spain province of Alta
California and were part of the expansion of the Spanish Empire into the most northern and western parts of Spanish North America.
</item 92>

<item 93>
History of the Rosary
Several Roman Catholic Marian churches around the world have also been named after the rosary, e.g. Our Lady of the Rosary Basilica, in Rosario Argentina, the
Rosary Basilica in Lourdes and Nossa Senhora do Rosário in Porto Alegre, Brazil.
</item 93>

<item 94>
Sobrado, A Pobra de Trives
Sobrado (San Salvador) is a parish in A Pobra de Trives municipality, Ourense province, Galicia region of north-west Spain. It lies towards the north-east of
the province.
</item 94>

<item 95>
Mission San Juan Capistrano
San Juan Capistrano, California 92675 Coordinates 33 ° 30 ′ 10 ''N 117 ° 39 ′ 46'' W ﻿ / ﻿ 33.50278 ° N 117.66278 ° W ﻿ / 33.50278; - 117.66278 Coordinates: 33
° 30 ′ 10 ''N 117 ° 39 ′ 46'' W ﻿ / ﻿ 33.50278 ° N 117.66278 ° W ﻿ / 33.50278; - 117.66278 Name as founded La Misión de San Juan Capistrano de Sajavit English
translation The Mission of Saint John Capistrano of Sajavit Patron Saint John of Capestrano Nickname (s) ``Jewel of the Missions ''`` Mission of the Swallow''
``Mission of the Tragedies ''Founding date October 30, 1775 (1st) November 1, 1776 (2nd) it was the 4th mission.
</item 95>

<item 96>
Marc H. Ellis
Marc H. Ellis (born 1952) is an American author, liberation theologian, and a retired University Professor of Jewish Studies, Professor of History and Director
of the Center for Jewish Studies at Baylor University. He is currently visiting professor of several international universities, including the University of
Innsbruck, Austria and the United Nations University for Peace, Costa Rica.
</item 96>

<item 97>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 97>

<item 98>
José Antunes Sobrinho
Brasília has also been the focus of modern-day literature. Published in 2008, The World In Grey: Dom Bosco's Prophecy, by author Ryan J. Lucero, tells an
apocalypticle story based on the famous prophecy from the late 19th century by the Italian saint Don Bosco. According to Don Bosco's prophecy: "Between
parallels 15 and 20, around a lake which shall be formed; A great civilization will thrive, and that will be the Promised Land." Brasília lies between the
parallels 15° S and 20° S, where an artificial lake (Paranoá Lake) was formed. Don Bosco is Brasília's patron saint.
</item 98>

<item 99>
Miramar, Tamaulipas
Miramar is a city near the southeastern tip of the state of Tamaulipas in Mexico. It is the largest city in the municipality of Altamira and third largest of
the Tampico Metropolitan Area. The city had a 2010 census population of 118,614, the seventh-largest community in the state, having passed Río Bravo since the
previous census.
</item 99>

<item 100>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 100>
=== END ITEM id=c23dc47670a0f4bb ===

=== ITEM id=9ed801f8449ee48c ===
Gold sentences and facts:
Sentence 0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 0.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 0.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 0.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 0.3: Myanmar lies to the southeast of the Himalayas.
  Fact 0.4: To Myanmar's west is the Bay of Bengal.
  Fact 0.5: To Myanmar's south is the Andaman Sea.
  Fact 0.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 1: Vat Yotkeo was a temple in Laos which was built between during the rule of King Sai Setthathirat. It was destroyed in 1828 by the Thais, who burned and pillaged Vientiane following the defeat of the last king of the Vientiane dynasty of Lan Xang, Chao Anouvong.
  Fact 1.0: Vat Yotkeo was a temple in Laos.
  Fact 1.1: Vat Yotkeo was built during the rule of King Sai Setthathirat.
  Fact 1.2: Vat Yotkeo was destroyed in 1828 by the Thais.
  Fact 1.3: The Thais burned and pillaged Vientiane following the defeat of Chao Anouvong.
  Fact 1.4: Chao Anouvong was the last king of the Vientiane dynasty of Lan Xang.
Sentence 2: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 2.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 2.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 2.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean.
  Fact 2.3: The Ottoman-Portuguese naval wars in the Indian Ocean occurred throughout the 16th century.
  Fact 2.4: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 2.5: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage.
  Fact 2.6: The new coinage followed the Ottoman pattern.
  Fact 2.7: The new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 3: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 3.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 3.1: The dynasty defeated Siam in 1614.
  Fact 3.2: The dynasty restored a smaller, more manageable kingdom encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 3.3: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 3.4: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 3.5: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 3.6: The trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 3.7: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 3.8: From the 1720s onward, the kingdom was beset with a nagging rebellion in Lan Na.
  Fact 3.9: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 3.10: Hanthawaddy forces sacked Ava in 1752.
  Fact 3.11: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.

Retrieved items:
<item 1>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 1>

<item 2>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 2>

<item 3>
Vat Yotkeo
Vat Yotkeo was a temple in Laos which was built between during the rule of King Sai Setthathirat. It was destroyed in 1828 by the Thais, who burned and pillaged
Vientiane following the defeat of the last king of the Vientiane dynasty of Lan Xang, Chao Anouvong.
</item 3>

<item 4>
Ho Chi Minh trail
Hồ Chí Minh Trail Southeastern Laos Ho Chi Minh Trail, 1967 Type Logistical system Site information Controlled by National Liberation Front Site history Built
1959 -- 1975 In use 1959 -- 1975 Battles / wars Operation Barrel Roll Operation Steel Tiger Operation Tiger Hound Operation Commando Hunt Cambodian Incursion
Operation Lam Son 719 Ho Chi Minh Campaign Operation Left Jab Operation Honorable Dragon Operation Diamond Arrow Project Copper Operation Phiboonpol Operation
Sayasila Operation Bedrock Operation Thao La Operation Black Lion Garrison information Past commanders Võ Bẩm Phan Trọng Tuệ Đồng Sỹ Nguyên Hoàng Thế Thiện
Garrison 5,000 -- 60,000
</item 4>

<item 5>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 5>

<item 6>
Laotian diaspora
The Laotian diaspora consists of roughly 800,000 (2.5 million estimated 2018 by Seangdao Somsy LHK LLX) people, both descendants of early emigrants from Laos,
as well as more recent refugees who escaped the country following its communist takeover as a result of the Laotian Civil War. The overwhelming majority of
overseas Laotians live in just three countries: Thailand, the United States, and France.
</item 6>

<item 7>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 7>

<item 8>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 8>

<item 9>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 9>

<item 10>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 10>
=== END ITEM id=9ed801f8449ee48c ===
