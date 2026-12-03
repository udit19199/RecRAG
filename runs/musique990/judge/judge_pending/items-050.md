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

=== ITEM id=d8b7187b5bb9627e ===
Gold sentences and facts:
Sentence 0: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 0.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 0.1: Neighboring districts of Wittenberg are, from west clockwise, Anhalt-Bitterfeld.
  Fact 0.2: Neighboring districts of Wittenberg include the district-free city of Dessau-Roßlau.
  Fact 0.3: Neighboring districts of Wittenberg include the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg.
  Fact 0.4: Neighboring districts of Wittenberg include the district of Nordsachsen in the Free State of Saxony.
Sentence 1: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 1.0: Before Martin Luther there were significant attempts to reform the Catholic Church, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 1.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 1.2: Luther began by criticising the sale of indulgences.
  Fact 1.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 1.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 1.5: The Protestant Reformation incorporated doctrinal changes including a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 1.6: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 1.7: The core motivation behind the doctrinal changes of the Reformation was theological.
  Fact 1.8: Many other factors played a part in the Reformation.
  Fact 1.9: Other factors in the Reformation included the rise of nationalism.
  Fact 1.10: Other factors in the Reformation included the Western Schism, which eroded loyalty to the Papacy.
  Fact 1.11: Other factors in the Reformation included the perceived corruption of the Roman Curia.
  Fact 1.12: Other factors in the Reformation included the impact of humanism.
  Fact 1.13: Other factors in the Reformation included the new learning of the Renaissance that questioned much traditional thought.
Sentence 2: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 2.0: Martin Luther had harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 2.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 2.2: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 2.3: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 2.4: Special attention is given to the assertion that Luther, some three hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view.
  Fact 2.5: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 2.6: The Immaculate Conception was undefined in the Church at that time.
  Fact 2.7: Luther maintained the sinlessness of Mary throughout her life.
  Fact 2.8: Early in his life, Luther considered the Assumption of Mary an understood fact.
  Fact 2.9: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 2.10: Luther later stopped celebrating the feast of the Assumption of Mary.
  Fact 2.11: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 2.12: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 2.13: Luther's views on Mary are intimately linked to his Christocentric theology and its consequences for liturgy and piety.
  Fact 2.14: Luther, while revering Mary, came to criticize the Papists for blurring the line between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature.
  Fact 2.15: Luther considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 2.16: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 2.17: The sermon was preached at Wittenberg only a month before Luther's death.
Sentence 3: Vincentas Sladkevičius, MIC (20 August 1920 – 28 May 2000) was a Lithuanian Cardinal of the Roman Catholic Church. He served as Archbishop of Kaunas from 1989 to 1996, and was elevated to the cardinalate in 1988.
  Fact 3.0: Vincentas Sladkevičius, MIC, was born 20 August 1920 and died 28 May 2000.
  Fact 3.1: Vincentas Sladkevičius was a Lithuanian Cardinal of the Roman Catholic Church.
  Fact 3.2: Vincentas Sladkevičius served as Archbishop of Kaunas from 1989 to 1996.
  Fact 3.3: Vincentas Sladkevičius was elevated to the cardinalate in 1988.

Retrieved items:
<item 1>
Slavyansky District
Slavyansky District () is an administrative district (raion), one of the thirty-eight in Krasnodar Krai, Russia. As a municipal division, it is incorporated as
Slavyansky Municipal District. It is located in the west of the krai. The area of the district is . Its administrative center is the town of Slavyansk-na-Kubani
(which is not administratively a part of the district). Population:
</item 1>

<item 2>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 2>

<item 3>
Martyrs' Shrine
The Martyrs' Shrine is a Roman Catholic church in Midland, Ontario, Canada, which is consecrated to the memory of the Canadian Martyrs, six Jesuit Martyrs and
two lay persons from the mission of Sainte-Marie among the Hurons. It is one of nine national shrines in Canada, including, among others, St. Joseph's Oratory
in Montreal and the Basilica of Sainte-Anne-de-Beaupré.
</item 3>

<item 4>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 4>

<item 5>
Saulkrasti Municipality
Saulkrasti Municipality () is a municipality in Vidzeme, Latvia. The municipality was formed in 2009 by reorganization of Saulkrasti town with its countryside
territory, with the administrative centre being Saulkrasti. In 2010 Saulkrasti parish was created from the countryside territory of Saulkrasti town.
</item 5>

<item 6>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 6>

<item 7>
Kaunas County
Kaunas County () is one of ten counties of Lithuania. It is in the centre of the country, and its capital is Kaunas. On 1 July 2010, the county administration
was abolished .
</item 7>

<item 8>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 8>

<item 9>
Mary, mother of Jesus
In the 19th century, a house near Ephesus in Turkey was found, based on the visions of Anne Catherine Emmerich, an Augustinian nun in Germany. It has since been
visited as the House of the Virgin Mary by Roman Catholic pilgrims who consider it the place where Mary lived until her assumption. The Gospel of John states
that Mary went to live with the Disciple whom Jesus loved,[Jn 19:27] identified as John the Evangelist.[citation needed] Irenaeus and Eusebius of Caesarea wrote
in their histories that John later went to Ephesus, which may provide the basis for the early belief that Mary also lived in Ephesus with John.
</item 9>

<item 10>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 10>

<item 11>
Vincentas Sladkevičius
Vincentas Sladkevičius, MIC (20 August 1920 – 28 May 2000) was a Lithuanian Cardinal of the Roman Catholic Church. He served as Archbishop of Kaunas from 1989
to 1996, and was elevated to the cardinalate in 1988.
</item 11>

<item 12>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 12>

<item 13>
Medardo Joseph Mazombwe
Medardo Joseph Mazombwe (24 September 1931 – 29 August 2013) was a Cardinal of the Catholic Church. He was the former Archbishop of the Roman Catholic
Archdiocese of Lusaka (1996–2006) and Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
</item 13>

<item 14>
Krzysztof Wiesiołowski
Krzysztof Wiesiołowski (died 1637) was a Polish nobleman, starost of Tykocin and Supraśl, Stolnik of Lithuania and Ciwun of Wilno before 1620, Court Marshal of
Lithuania from 1619, Krajczy of Lithuania from 1620, and Grand Marshal of Lithuania from 1635.
</item 14>

<item 15>
Catholic Church in Lesotho
Many Christians still practice their traditional cultural beliefs and rituals along with Christianity. The Catholic Church has fused some aspects of local
culture into its services. For example, the singing of hymns during services has developed into a local and traditional way of singing (a repetitive call and
response style) in Sesotho, the indigenous language, as well as English. In addition priests are seen dressed in local dress during services.
</item 15>

<item 16>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 16>

<item 17>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 17>

<item 18>
Laisvės alėja
Laisvės Alėja (literally Liberty Boulevard or Liberty Avenue) is a prominent pedestrian street in the city of Kaunas, Lithuania. It stretches between the
St. Michael the Archangel's Byzantine-style church to the Central Post Office and Tadas Ivanauskas Zoological Museum, around the Kaunas Old Town, the oldest
section of Kaunas. For a long time it was the main commercial district of Kaunas.
</item 18>

<item 19>
El Valle del Espíritu Santo
El Valle del Espíritu Santo is a village near Porlamar, in the Nueva Esparta state of Venezuela. Founded as the capital of the island in 1529, El Valle del
Espíritu Santo is just north of Porlamar. It is the birth town of Santiago Mariño and his sister, Concepción Mariño, as well as where the patron of the island,
the Virgin of El Valle appeared. In the village there is a has a pink-and-white church (see below) honoring the Virgen del Valle. Visitors go to the village all
year-round, but especially on her feast day in early September.
</item 19>

<item 20>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 20>

<item 21>
Esztergom Basilica
The Primatial Basilica of the Blessed Virgin Mary Assumed Into Heaven and St Adalbert (), also known as the Esztergom Basilica (), is an ecclesiastic basilica
in Esztergom, Hungary, the mother church of the Archdiocese of Esztergom-Budapest, and the seat of the Catholic Church in Hungary. It is dedicated to the Saint
Mary of the Assumption and Saint Adalbert.
</item 21>

<item 22>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 22>

<item 23>
Dissolution of the Soviet Union
In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's
Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of
stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people
participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras
Shevchenko.
</item 23>

<item 24>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 24>

<item 25>
Marcinkus
Marcinkus is a one-man play, by American author Tom Flannery based on the life of Roman Catholic Archbishop Paul Marcinkus.
</item 25>

<item 26>
Roman Catholic Archdiocese of Washington
Archdiocese of Washington Archidioecesis Vashingtonensis Location Country United States Territory District of Columbia plus counties of Montgomery, Prince
George's, St. Mary's, Calvert, and Charles in Maryland Ecclesiastical province Washington Statistics Area 2,104 sq mi (5,450 km) Population - Total - Catholics
(as of 2014) 2,867,377 630,823 (22.0%) Parishes 139 Information Denomination Roman Catholic Rite Roman Rite Established November 15, 1947 (70 years ago)
Cathedral Cathedral of St. Matthew the Apostle Patron saint St. Matthew Current leadership Pope Francis Metropolital Archbishop Cardinal Donald Wuerl Auxiliary
Bishops Mario E. Dorsonville Roy Edward Campbell Emeritus Bishops Theodore Edgar Cardinal McCarrick Francisco González Valer Website www.adw.org
</item 26>

<item 27>
1939 German ultimatum to Lithuania
Klaipėda (German: Memel), an important seaport in East Prussia, was detached from Germany by Article 28 of the Treaty of Versailles and was governed by the
Allies according to Article 99. France assumed administration of the region while Lithuania continued to lobby for its control, claiming that it should belong
to Lithuania as it had a significant Lithuanian population (see Lithuania Minor) and was that country's only access to the Baltic Sea. Poland also laid claim to
the territory. As the Allies were hesitant to make a decision and it seemed that the region would remain a free state much like the Free City of Danzig,
Lithuania took the initiative and organized the Klaipėda Revolt in January 1923. Soviet Russia and Germany supported the action. The region, as an autonomous
territory with its own parliament (Klaipėda Parliament), was attached to Lithuania. The region covered about 2,400 km² and had a population of approximately
140,000.During the 1920s, Lithuania and Germany maintained a relatively normal relationship as they were united by anti-Polish sentiment.
</item 27>

<item 28>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 28>

<item 29>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 29>

<item 30>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 30>

<item 31>
The Martyrdom of Saint Lawrence (Titian)
The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned
a second version in 1567 for the basilica at El Escorial.
</item 31>

<item 32>
Kaributas
Kaributas was born some time after 1350 (exact date is unknown) to Algirdas of Lithuania and Uliana of Tver. Born a pagan, around 1380 he was baptised in the
Orthodox rite and became the prince of Severian Novgorod. He adopted the Christian name of Dmitry and hence is sometimes referred to as Dmitry Korybut (a
combination of his Slavicised Lithuanian name Kaributas and his Christian name). He appeared in politics during the Lithuanian Civil War (1381–1384) when he
supported his brother Jogaila against his uncle Kęstutis and cousin Vytautas. In 1382 he began a rebellion in Severian Novgorod, engaging Kęstutis' forces so
that Jogaila could attack and capture lightly guarded Vilnius, capital of the Grand Duchy. He also witnessed the Treaty of Dubysa with the Teutonic Knights.
</item 32>

<item 33>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 33>

<item 34>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 34>

<item 35>
Szlachta
About that time the "executionist movement" (Polish: "egzekucja praw"--"execution of the laws") began to take form. Its members would seek to curb the power of
the magnates at the Sejm and to strengthen the power of king and country. In 1562 at the Sejm in Piotrków they would force the magnates to return many leased
crown lands to the king, and the king to create a standing army (wojsko kwarciane). One of the most famous members of this movement was Jan Zamoyski. After his
death in 1605, the movement lost its political force.
</item 35>

<item 36>
Mary, mother of Jesus
Ephesus is a cultic centre of Mary, the site of the first Church dedicated to her and the rumoured place of her death. Ephesus was previously a centre for
worship of Artemis a virgin goddess. The Temple of Artemis at Ephesus being regarded as one of the Seven Wonders of the Ancient World The cult of Mary was
furthered by Queen Theodora in the 6th Century. According to William E. Phipps, in the book Survivals of Roman Religion "Gordon Laing argues convincingly that
the worship of Artemis as both virgin and mother at the grand Ephesian temple contributed to the veneration of Mary."
</item 36>

<item 37>
Vevče
Vevče (; in older sources also "Velče") is a formerly independent settlement in the eastern part of the capital Ljubljana in central Slovenia. It was part of
the traditional region of Upper Carniola and is now included with the rest of the municipality in the Central Slovenia Statistical Region.
</item 37>

<item 38>
Đakovo Cathedral
The Đakovo Cathedral or Cathedral basilica of St. Peter () is the cathedral of the Roman Catholic Archdiocese of Đakovo-Osijek in Đakovo, Croatia.
</item 38>

<item 39>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 39>

<item 40>
Ľudovít Štúr
Ľudovít Velislav Štúr (; ; 28 October 1815, Uhrovec (Zayugróc), near Bánovce nad Bebravou (Bán) – 12 January 1856, Modra (Modor)), known in his era as Ludevít
Štúr, was the leader of the Slovak national revival in the 19th century, and the author of the Slovak language standard, eventually leading to the contemporary
Slovak literary language. Štúr was an organizer of the Slovak volunteer campaigns during the Hungarian Revolution of 1848. He was also a politician, poet,
journalist, publisher, teacher, philosopher, linguist and member of the Hungarian Parliament.
</item 40>

<item 41>
Trial of Daniel Dean
The Daniel Dean Trial of Scott County, Virginia was a trial that took place in the town of Estiville (Gate City), Virginia in July 1877. What makes this trial
unique is that it was the first and only time that an individual was convicted of murder in the state of Virginia based solely on circumstantial evidence.
</item 41>

<item 42>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 42>

<item 43>
Senica District
Senica District ("okres Senica") is a district in the Trnava Region of western Slovakia. The district is relatively rich in natural resources oil, gas, lignite.
It is industrial district, in the late period had been established here new industrial facilities. Senica District in its present borders had been established
in 1996. Administrative, cultural and economic center is its seat and largest town Senica. In Senica District is located spa Smrdáky and of cultural importance
is also basilica in Šaštín.
</item 43>

<item 44>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 44>

<item 45>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 45>

<item 46>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 46>

<item 47>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 47>

<item 48>
Spyrydon Lytvynovych
Spyrydon Lytvynovych was born on 6 December 1810 in Nadrichne, in Berezhany Raion, in Austrian Galicia (present-day Ukraine). He graduated of philosophy and
theology at the University of Lviv. He was ordained priest on 19 July 1835 and returned to Galicia where he served as preached and teacher of religion. In
February 1848 he was appointed as Greek Catholic pastor of the St. Barbara parish in Wien. Soon after he was appointed honorary Canon, and in 1852 he became the
first rector of the newly established Greek Catholic seminary.
</item 48>

<item 49>
Iglesia Maradoniana
The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they
believe to be the best player of all time.
</item 49>

<item 50>
Mariánská Týnice
Mariánská Týnice is a former pilgrimage destination in Bohemia, now the Czech Republic, with the Baroque Church of the Annunciation and the Cistercian Provost
Office built by Jan Santini Aichel in the 18th century.
</item 50>
=== END ITEM id=d8b7187b5bb9627e ===

=== ITEM id=a33e10152d2a895c ===
Gold sentences and facts:
Sentence 0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 0.0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark.
  Fact 0.1: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 0.2: Fort Hill was the home from 1825 to 1850 of John C. Calhoun.
  Fact 0.3: John C. Calhoun was a leading national politician of the period.
  Fact 0.4: Fort Hill is now a museum and library maintained in John C. Calhoun's memory.
Sentence 1: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 1.0: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries.
  Fact 1.1: In March's Super Tuesday, Kerry won the Minnesota caucuses.
  Fact 1.2: Dean withdrew from the race two weeks before Super Tuesday.
  Fact 1.3: Dean won his home state of Vermont.
  Fact 1.4: Edwards finished only slightly behind Kerry in Georgia.
  Fact 1.5: Edwards failed to win a single state other than South Carolina.
  Fact 1.6: Edwards chose to withdraw from the presidential race.
  Fact 1.7: Sharpton followed Edwards in withdrawing from the presidential race a couple weeks later.
  Fact 1.8: Kuninch did not leave the race officially until July.
Sentence 2: WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
  Fact 2.0: WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States.
  Fact 2.1: WEKL is licensed by the Federal Communications Commission (FCC) to Augusta, Georgia.
  Fact 2.2: WEKL broadcasts on 102.3 MHz with an ERP of 1.5 kW.
  Fact 2.3: WEKL's studios are located at the Augusta Corporate Center.
  Fact 2.4: The market's other iHeartMedia owned sister stations in Augusta are located at the Augusta Corporate Center.
  Fact 2.5: WEKL's transmitter is located in Augusta near Fort Gordon.
Sentence 3: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 3.0: The comparison table lists Clemson University and University of South Carolina.
  Fact 3.1: Clemson University is located in Clemson; University of South Carolina is located in Columbia.
  Fact 3.2: Clemson University has 23,406 students; University of South Carolina has 34,618 students.
  Fact 3.3: Clemson University's school colors are Clemson Orange and Regalia; University of South Carolina's are Garnet and Black.
  Fact 3.4: Clemson University's nickname is Tigers; University of South Carolina's nickname is Gamecocks.
  Fact 3.5: Clemson University's mascot is The Tiger and The Tiger Cub; University of South Carolina's mascot is Cocky.
  Fact 3.6: Clemson University has 5 national championships; University of South Carolina has 10.

Retrieved items:
<item 1>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 1>

<item 2>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 2>

<item 3>
University of Notre Dame
The television station, NDtv, grew from one show in 2002 to a full 24-hour channel with original programming by September 2006. WSND-FM serves the student body
and larger South Bend community at 88.9 FM, offering students a chance to become involved in bringing classical music, fine arts and educational programming,
and alternative rock to the airwaves. Another radio station, WVFI, began as a partner of WSND-FM. More recently, however, WVFI has been airing independently and
is streamed on the Internet.
</item 3>

<item 4>
UConn Huskies women's basketball
UConn owns the two longest winning streaks, any gender, in college basketball history. The longest streak, 111 straight wins, started with a win against
Creighton on November 23, 2014, and ended on March 31, 2017 when a buzzer - beater at the end of the overtime caused a loss in the 2017 NCAA Final Four by
Mississippi State. The second streak counts 90 consecutive wins, including two undefeated seasons (2008 -- 09 and 2009 -- 10), and was delimited by two losses
against Stanford, the first on April 6, 2008 in the National Semifinals of the NCAA Tournament, and the second -- three seasons later -- on December 19, 2010.
</item 4>

<item 5>
Wes Schulmerich
Edward Wesley Schulmerich (August 21, 1901 – June 26, 1985) was an American Major League Baseball player from the state of Oregon. A native of the state, he
played baseball and football at what is now Oregon State University where he participated in three sports. On the football team, he played three positions and
earned the nickname of Ironhorse and all-conference honors. In baseball, he was a right-handed outfielder and after leaving school started his professional
career in the minor leagues. Schulmerich then became the first player from the school to make it to the Major Leagues, playing for three teams in the early
1930s. He is a member of the Oregon State University Sports Hall of Fame and the Oregon Sports Hall of Fame.
</item 5>

<item 6>
Penn State Nittany Lions football
Established in 1887, the Nittany Lions have achieved numerous on - field successes, the most notable of which include two consensus national championships (1982
and 1986), four Big Ten Conference Championships (in 1994, 2005, 2008, and 2016), and 48 appearances in college bowl games, with a postseason bowl record of 29
-- 17 -- 2. The team is also # 8 all - time in total - wins, one game behind Oklahoma and Alabama. The Nittany Lions play their home games at Beaver Stadium,
located on - campus in University Park, Pennsylvania. With an official seating capacity of 106,572, Beaver Stadium is the second - largest stadium in the
western hemisphere, behind only Michigan Stadium in Ann Arbor, Michigan. The team is currently coached by James Franklin.
</item 6>

<item 7>
University of Kansas
The University of Kansas (KU) is a public research university and the largest in the U.S. state of Kansas. KU branch campuses are located in the towns of
Lawrence, Wichita, Overland Park, Salina, and Kansas City, Kansas, with the main campus located in Lawrence on Mount Oread, the highest location in Lawrence.
Founded March 21, 1865, the university was opened in 1866, under a charter granted by the Kansas State Legislature in 1864 following enabling legislation passed
in 1863 under the Kansas State Constitution, adopted two years after the 1861 admission of the former Kansas Territory as the 34th state into the Union
following a very famous bloody internal civil war known as "Bleeding Kansas" during the 1850s.
</item 7>

<item 8>
Missouri Western State University
Missouri Western State University was founded in 1915 as a two-year institution called St. Joseph Junior College and held courses in the original location of
Central High School at 13th and Patee. In 1933 when Central High School moved to its current location the junior college relocated to the Robidoux Polytechnic
High School building at 10th Street between Edmond and Charles. In 1917 it adopted the Griffon as its mascot.
</item 8>

<item 9>
WNEC-FM
WNEC-FM (91.7 FM) is a radio station licensed to serve Henniker, New Hampshire. The station is owned by New England College. It airs a college radio format.
</item 9>

<item 10>
Arkansas Razorbacks football
The Arkansas Razorbacks football program represents the University of Arkansas, located in Fayetteville, Arkansas, in the sport of American football. The
Razorbacks compete in the Football Bowl Subdivision (FBS) of the National Collegiate Athletic Association (NCAA) and the Western Division of the Southeastern
Conference (SEC). The program has 1 claimed national championship awarded by the Football Writers Association of America (FWAA) and Helms Athletic Foundation
(HAF) in 1964, 1 unclaimed national championship awarded by the Foundation for the Analysis of Competitions and Tournaments (FACT) in 1977, 13 conference
championships, 45 All - Americans, and an all - time record of 701 -- 475 -- 40. The Razorbacks are the 23rd - ranked team in college football history by total
number of wins. Home games are played at locations on or near the two largest campuses of the University of Arkansas System: Donald W. Reynolds Razorback
Stadium in Fayetteville, and War Memorial Stadium in Little Rock.
</item 10>

<item 11>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 11>

<item 12>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 12>

<item 13>
Longest NCAA Division I football winning streaks
In American college football the longest NCAA Division I winning streak is held by the University of Oklahoma Sooners, who won 47 consecutive games between 1953
and 1957. The longest FCS winning streak is held by the North Dakota State Bison who won 33 consecutive games between 2012 and 2014.
</item 13>

<item 14>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 14>

<item 15>
NCAA Division I Women's Basketball Tournament
NCAA Division I Women's Basketball Tournament Current season, competition or edition: 2018 NCAA Division I Women's Basketball Tournament Sport Women's
Basketball Founded 1982 No. of teams 64 Country NCAA Division I (USA) Most recent champion (s) South Carolina (1st) Most titles Connecticut (11) TV partner (s)
ESPN, ESPN2, ESPNU, WatchESPN Official website NCAA.com
</item 15>

<item 16>
Pennsylvania State University
The Pennsylvania State University (commonly referred to as Penn State or PSU) is a state - related, land - grant, doctoral university with campuses and
facilities throughout Pennsylvania. Founded in 1855, the university has a stated threefold mission of teaching, research, and public service. Its instructional
mission includes undergraduate, graduate, professional and continuing education offered through resident instruction and online delivery. Its University Park
campus, the flagship campus, lies within the Borough of State College and College Township. It has two law schools: Penn State Law, on the school's University
Park campus, and Dickinson Law, located in Carlisle, 90 miles south of State College. The College of Medicine is located in Hershey. Penn State has another 19
commonwealth campuses and 5 special mission campuses located across the state. Penn State has been labeled one of the ``Public Ivies, ''a publicly funded
university considered as providing a quality of education comparable to those of the Ivy League.
</item 16>

<item 17>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 17>

<item 18>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 18>

<item 19>
WUOT
WUOT (91.9 FM) is the National Public Radio member station in Knoxville, Tennessee. Owned by the University of Tennessee, it airs a mix of news, classical music
and jazz, along with programming from NPR, American Public Media and Public Radio International. The station is also broadcast on HD radio. It primarily
features classical music programming, but carries NPR news programs daily, as well as jazz music for ninety minutes every weeknight and all evening on Fridays
and folk music Saturday evenings. Its studios are located in the Communications Building on the UT campus.
</item 19>

<item 20>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 20>
=== END ITEM id=a33e10152d2a895c ===
