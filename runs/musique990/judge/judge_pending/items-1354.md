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

=== ITEM id=22d67f10d1d39f43 ===
Gold sentences and facts:
Sentence 0: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 0.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 0.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 0.2: The Black Death ravaged Europe for three years before it continued on into Russia.
  Fact 0.3: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 0.4: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 0.5: Plague epidemics in London reduced its population by 10 to 30% during those years.
  Fact 0.6: Over 10% of Amsterdam's population died in 1623–25.
  Fact 0.7: Over 10% of Amsterdam's population died in 1635–36.
  Fact 0.8: Over 10% of Amsterdam's population died in 1655.
  Fact 0.9: Over 10% of Amsterdam's population died in 1664.
  Fact 0.10: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 0.11: The plague of 1576–77 killed 50,000 in Venice.
  Fact 0.12: The plague of 1576–77 in Venice killed almost a third of the population.
  Fact 0.13: Late outbreaks in central Europe included the Italian Plague of 1629–1631.
  Fact 0.14: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 0.15: Late outbreaks in central Europe included the Great Plague of Vienna in 1679.
  Fact 0.16: Over 60% of Norway's population died in 1348–50.
  Fact 0.17: The last plague outbreak ravaged Oslo in 1654.
Sentence 1: Scanderbeg (; RV 732) is an opera ("dramma per musica") in three acts composed by Antonio Vivaldi to an Italian libretto by Antonio Salvi. It was first performed at the Teatro della Pergola in Florence on 22 June 1718 to mark the re-opening of the theatre to public performances. While the libretto has been preserved, only fragments of the original score remain.
  Fact 1.0: Scanderbeg (RV 732) is an opera ('dramma per musica') in three acts.
  Fact 1.1: Scanderbeg was composed by Antonio Vivaldi.
  Fact 1.2: Scanderbeg has an Italian libretto by Antonio Salvi.
  Fact 1.3: Scanderbeg was first performed at the Teatro della Pergola in Florence on 22 June 1718.
  Fact 1.4: The first performance of Scanderbeg marked the re-opening of the theatre to public performances.
  Fact 1.5: The libretto of Scanderbeg has been preserved.
  Fact 1.6: Only fragments of the original score of Scanderbeg remain.
Sentence 2: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 2.0: Orlando furioso RV 819 is a three-act opera.
  Fact 2.1: Orlando furioso RV 819 was staged at Teatro San Angelo, Venice in 1714.
  Fact 2.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 2.3: Orlando furioso RV 819 is only partly related to Vivaldi's better-known Orlando furioso (RV 728) of 1727.
  Fact 2.4: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 2.5: Ristori's Orlando furioso was very successfully staged by Vivaldi and his father's 'impresa' in 1713.
  Fact 2.6: The music of Ristori's Orlando furioso survives in a few fragments retained in the score of RV 819.
  Fact 2.7: Vivaldi's first cataloguer, Peter Ryom, did not assign the opera a RV number.
  Fact 2.8: Peter Ryom catalogued the opera as RV Anh. 84.
  Fact 2.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.

Retrieved items:
<item 1>
Hellenistic period
During the Hellenistic period the importance of Greece proper within the Greek-speaking world declined sharply. The great centers of Hellenistic culture were
Alexandria and Antioch, capitals of Ptolemaic Egypt and Seleucid Syria respectively. The conquests of Alexander greatly widened the horizons of the Greek world,
making the endless conflicts between the cities which had marked the 5th and 4th centuries BC seem petty and unimportant. It led to a steady emigration,
particularly of the young and ambitious, to the new Greek empires in the east. Many Greeks migrated to Alexandria, Antioch and the many other new Hellenistic
cities founded in Alexander's wake, as far away as modern Afghanistan and Pakistan.
</item 1>

<item 2>
The Faerie Queene
Throughout The Faerie Queene, Spenser creates ``a network of allusions to events, issues, and particular persons in England and Ireland ''including Mary, Queen
of Scots, the Spanish Armada, the English Reformation, and even the Queen herself. It is also known that James VI of Scotland read the poem, and was very
insulted by Duessa -- a very negative depiction of his mother, Mary, Queen of Scots. The Faerie Queene was then banned in Scotland. This led to a significant
decrease in Elizabeth's support for the poem. Within the text, both the Faerie Queene and Belphoebe serve as two of the many personifications of Queen
Elizabeth, some of which are`` far from complimentary''.
</item 2>

<item 3>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 3>

<item 4>
Siege of Germanicia
The Siege of Germanicia or Marash was led by Muslim forces of the Rashidun Caliphate during their campaigns in Anatolia in 638. The city surrendered without
much bloodshed. This expedition is important because it marks the end of the military career of the legendary Arab Muslim general Khalid ibn Walid, who was
dismissed from the army a few months after his return from the expedition.
</item 4>

<item 5>
William Shakespeare
William Shakespeare was the son of John Shakespeare, an alderman and a successful glover (glove-maker) originally from Snitterfield, and Mary Arden, the
daughter of an affluent landowning farmer. He was born in Stratford-upon-Avon and baptised there on 26 April 1564. His actual date of birth remains unknown, but
is traditionally observed on 23 April, Saint George's Day. This date, which can be traced to a mistake made by an 18th-century scholar, has proved appealing to
biographers because Shakespeare died on the same date in 1616. He was the third of eight children, and the eldest surviving son.
</item 5>

<item 6>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 6>

<item 7>
Mandolin
Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6) and two concertos for two mandolins and orchestra. Wolfgang Amadeus Mozart placed it
in his 1787 work Don Giovanni and Beethoven created four variations of it. Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il
giovane in 1707 and George Frideric Handel composed Alexander Balus in 1748. Others include Giovani Battista Gervasio (Sonata in D major for Mandolin and Basso
Continuo), Giuseppe Giuliano (Sonata in D major for Mandolin and Basso Continuo), Emanuele Barbella (Sonata in D major for Mandolin and Basso Continuo),
Domenico Scarlatti (Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo), and Addiego Guerra (Sonata in G major for Mandolin and Basso Continuo).
</item 7>

<item 8>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 8>

<item 9>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or the Plague, was one of the most devastating pandemics in human history, resulting in the
deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in several
forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects on the
course of European history.
</item 9>

<item 10>
Giovanni Battista Lampugnani
Giovanni Battista Lampugnani (c. 1708 – 2 June 1786) was an Italian composer, born in Milan. He studied in Naples where he made his debut as a composer of opera
in 1732. In 1743 he went to London to take over the Opera from Baldassare Galuppi at the King's Theatre, but he soon returned to Milan. Lampugnani later became
the "maestro al cembalo" (meaning "master of the harpsichord") in 1779 at the Teatro alla Scala.
</item 10>

<item 11>
Hampartsoum Limondjian
Using his own system, Hampartsoum Limondjian transcribed most of 18th century Turkish music compositions in a collection of six books, which he presented to
Selim III. Only two of the originals survive to date and are preserved at the Istanbul Municipal Conservatory Library. As the dominant notation for Turkish and
Armenian music, the Hamparsum notation was instrumental in the transcription and survival of thousands of pieces of music, and was surpassed only in modern
times in its use for Turkish classical music. The notation system is still in use by the Armenian Apostolic Church.
</item 11>

<item 12>
Ottoman Empire
Economic and political migrations made an impact across the empire. For example, the Russian and Austria-Habsburg annexation of the Crimean and Balkan regions
respectively saw large influxes of Muslim refugees – 200,000 Crimean Tartars fleeing to Dobruja. Between 1783 and 1913, approximately 5–7 million refugees
flooded into the Ottoman Empire, at least 3.8 million of whom were from Russia. Some migrations left indelible marks such as political tension between parts of
the empire (e.g. Turkey and Bulgaria) whereas centrifugal effects were noticed in other territories, simpler demographics emerging from diverse populations.
Economies were also impacted with the loss of artisans, merchants, manufacturers and agriculturists. Since the 19th century, a large proportion of Muslim
peoples from the Balkans emigrated to present-day Turkey. These people are called Muhacir. By the time the Ottoman Empire came to an end in 1922, half of the
urban population of Turkey was descended from Muslim refugees from Russia.
</item 12>

<item 13>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 13>

<item 14>
Alessandro Zezzos
He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of
the People".
</item 14>

<item 15>
Muslim world
Dante Alighieri's Divine Comedy, derived features of and episodes about Bolgia from Arabic works on Islamic eschatology: the Hadith and the Kitab al-Miraj
(translated into Latin in 1264 or shortly before as Liber Scale Machometi) concerning the ascension to Heaven of Muhammad, and the spiritual writings of Ibn
Arabi. The Moors also had a noticeable influence on the works of George Peele and William Shakespeare. Some of their works featured Moorish characters, such as
Peele's The Battle of Alcazar and Shakespeare's The Merchant of Venice, Titus Andronicus and Othello, which featured a Moorish Othello as its title character.
These works are said to have been inspired by several Moorish delegations from Morocco to Elizabethan England at the beginning of the 17th century.
</item 15>

<item 16>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered; Banquo's son, Fleance,
escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 16>

<item 17>
Middle Ages
Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and
comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de
geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth
(d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von
Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the
kings of England.
</item 17>

<item 18>
Middle Ages
It covered much of Western Europe, but later succumbed to the pressures of internal civil wars combined with external invasions—Vikings from the north, Magyars
from the east, and Saracens from the south.
</item 18>

<item 19>
Frédéric Chopin
In September 1828 Chopin, while still a student, visited Berlin with a family friend, zoologist Feliks Jarocki, enjoying operas directed by Gaspare Spontini and
attending concerts by Carl Friedrich Zelter, Felix Mendelssohn and other celebrities. On an 1829 return trip to Berlin, he was a guest of Prince Antoni
Radziwiłł, governor of the Grand Duchy of Posen—himself an accomplished composer and aspiring cellist. For the prince and his pianist daughter Wanda, he
composed his Introduction and Polonaise brillante in C major for cello and piano, Op. 3.
</item 19>

<item 20>
Acral necrosis
Acral necrosis is a symptom common in bubonic plague. The striking black discoloration of skin and tissue, primarily on the extremities (``acral ''), is
commonly thought to have given rise to the name`` Black Death,'' associated both with the disease and the pandemic which occurred in the 14th century. The term
in fact came from the figural sense of ``black '', that is ghastly, lugubrious or dreadful.
</item 20>

<item 21>
Black Death
In addition to arguing that the rat population was insufficient to account for a bubonic plague pandemic, sceptics of the bubonic plague theory point out that
the symptoms of the Black Death are not unique (and arguably in some accounts may differ from bubonic plague); that transference via fleas in goods was likely
to be of marginal significance; and that the DNA results may be flawed and might not have been repeated elsewhere, despite extensive samples from other mass
graves. Other arguments include the lack of accounts of the death of rats before outbreaks of plague between the 14th and 17th centuries; temperatures that are
too cold in northern Europe for the survival of fleas; that, despite primitive transport systems, the spread of the Black Death was much faster than that of
modern bubonic plague; that mortality rates of the Black Death appear to be very high; that, while modern bubonic plague is largely endemic as a rural disease,
the Black Death indiscriminately struck urban and rural areas; and that the pattern of the Black Death, with major outbreaks in the same areas separated by 5 to
15 years, differs from modern bubonic plague—which often becomes endemic for decades with annual flare-ups.
</item 21>

<item 22>
Gregorian calendar
Easter was the Sunday after the 15th day of this moon, whose 14th day was allowed to precede the equinox. Where the two systems produced different dates there
was generally a compromise so that both churches were able to celebrate on the same day. By the 10th century all churches (except some on the eastern border of
the Byzantine Empire) had adopted the Alexandrian Easter, which still placed the vernal equinox on 21 March, although Bede had already noted its drift in 725—it
had drifted even further by the 16th century.
</item 22>

<item 23>
Giovanni Cifolelli
Giovanni Cifolelli was an Italian mandolin virtuoso and dramatic composer whose date and place of birth are unknown. In 1764 he made his appearance in Paris as
a mandolin virtuoso and was highly esteemed, both as a performer and teacher. He published his "Method for the mandolin" while residing in Paris, which met with
great success throughout France, being the most popular of its period.
</item 23>

<item 24>
Battle of Preveza
The Battle of Preveza was a naval battle that took place on 28 September 1538 near Preveza in northwestern Greece between an Ottoman fleet and that of a
Christian alliance assembled by Pope Paul III in which the Ottoman fleet defeated the allies. It occurred in the same area in the Ionian Sea as the Battle of
Actium, 31 BC. It was one of the three largest sea battles that took place in the sixteenth century Mediterranean.
</item 24>

<item 25>
Middle Ages
The most commonly given starting point for the Middle Ages is 476, first used by Bruni.[A] For Europe as a whole, 1500 is often considered to be the end of the
Middle Ages, but there is no universally agreed upon end date. Depending on the context, events such as Christopher Columbus's first voyage to the Americas in
1492, the conquest of Constantinople by the Turks in 1453, or the Protestant Reformation in 1517 are sometimes used. English historians often use the Battle of
Bosworth Field in 1485 to mark the end of the period. For Spain, dates commonly used are the death of King Ferdinand II in 1516, the death of Queen Isabella I
of Castile in 1504, or the conquest of Granada in 1492. Historians from Romance-speaking countries tend to divide the Middle Ages into two parts: an earlier
"High" and later "Low" period. English-speaking historians, following their German counterparts, generally subdivide the Middle Ages into three intervals:
"Early", "High", and "Late".
</item 25>

<item 26>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 26>

<item 27>
Greece
The following era was marked by instability, as over 1.5 million propertyless Greek refugees from Turkey had to be integrated into Greek society. Because the
term "Greeks" in the exchange was based on religion Cappadocian Greeks, Pontian Greeks, and non Greek followers of Greek Orthodoxy were all subject to the
exchange as well. Many of these refugees couldn't even speak the language, and were from alien environments, such as the case of the non Greeks and
Cappadocians. The refugees also made a dramatic post war population boost, as the amount of refugees was more than a quarter of Greece's prior population. The
task was undertaken by settling the Pontians and Cappadocians in the Macedonian mountains, where they would adapt better, and settling the Demotic speakers and
non Greeks in the Greek Isles and cities, where they were already adapted to.
</item 27>

<item 28>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 28>

<item 29>
Huns
Bleda died in 445, with some historians speculating that his death was at the hands of Attila. With his brother gone, Attila was able to establish undisputed
control over his subjects. In 447, Attila turned the Huns back toward the Eastern Roman Empire once more. His invasion of the Balkans and Thrace was
devastating. The Eastern Roman Empire was already beset by internal problems, such as famine and plague, as well as riots and a series of earthquakes in
Constantinople itself. A last - minute rebuilding of its walls preserved Constantinople unscathed. Victory over a Roman army left the Huns virtually
unchallenged in Eastern Roman lands and they raided as far south as Thermopylae. Only disease forced them to retreat, and the war came to an end in 449 with an
agreement in which the Romans agreed to pay Attila an annual tribute of 2100 pounds of gold. Our only first - hand account of conditions among the Huns and of
Attila himself is by Priscus, an official in the peace embassy to Attila.
</item 29>

<item 30>
Black Death
Medical knowledge had stagnated during the Middle Ages. The most authoritative account at the time came from the medical faculty in Paris in a report to the
king of France that blamed the heavens, in the form of a conjunction of three planets in 1345 that caused a "great pestilence in the air". This report became
the first and most widely circulated of a series of plague tracts that sought to give advice to sufferers. That the plague was caused by bad air became the most
widely accepted theory. Today, this is known as the Miasma theory. The word 'plague' had no special significance at this time, and only the recurrence of
outbreaks during the Middle Ages gave it the name that has become the medical term.
</item 30>

<item 31>
Battle of Zenta
The Battle of Zenta or Battle of Senta, fought on 11 September 1697 just south of Zenta (Serbian: Senta; then part of the Ottoman Empire; today in Serbia), on
the east side of the Tisa river, was a major engagement in the Great Turkish War (1683–1699) and one of the most decisive defeats in Ottoman history. In a
surprise attack, Habsburg Imperial forces routed the Ottoman army which was crossing the river. At the cost of a few hundred losses, the Habsburg forces
inflicted thousands of casualties on the Ottomans, dispersed the remainder and captured the Ottoman treasure. As an immediate consequence, the Ottoman Empire
lost control over Banat, while in the long run, the Habsburg victory at Zenta was the last decisive step that forced the Ottoman Empire into the Treaty of
Karlowitz (1699), ending the Ottoman control of large parts of Central Europe.
</item 31>

<item 32>
Classical music
Burgh (2006), suggests that the roots of Western classical music ultimately lie in ancient Egyptian art music via cheironomy and the ancient Egyptian orchestra,
which dates to 2695 BC. This was followed by early Christian liturgical music, which itself dates back to the Ancient Greeks[citation needed]. The development
of individual tones and scales was made by ancient Greeks such as Aristoxenus and Pythagoras. Pythagoras created a tuning system and helped to codify musical
notation. Ancient Greek instruments such as the aulos (a reed instrument) and the lyre (a stringed instrument similar to a small harp) eventually led to the
modern-day instruments of a classical orchestra. The antecedent to the early period was the era of ancient music before the fall of the Roman Empire (476 AD).
Very little music survives from this time, most of it from ancient Greece.
</item 32>

<item 33>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 33>

<item 34>
Palermo
As the Roman Empire was falling apart, Palermo fell under the control of several Germanic tribes. The first were the Vandals in 440 AD under the rule of their
king Geiseric. The Vandals had occupied all the Roman provinces in North Africa by 455 establishing themselves as a significant force. They acquired Corsica,
Sardinia and Sicily shortly afterwards. However, they soon lost these newly acquired possessions to the Ostrogoths. The Ostrogothic conquest under Theodoric the
Great began in 488; Theodoric supported Roman culture and government unlike the Germanic Goths. The Gothic War took place between the Ostrogoths and the Eastern
Roman Empire, also known as the Byzantine Empire. Sicily was the first part of Italy to be taken under control of General Belisarius who was commissioned by
Eastern Emperor. Justinian I solidified his rule in the following years.
</item 34>

<item 35>
Artaserse (Vinci)
Artaserse is an opera ("dramma per musica") in three acts composed by Leonardo Vinci to an Italian libretto by Metastasio. This was the first of many musical
settings of arguably Metastasio's most popular libretto, and Vinci and Metastasio were known to have collaborated closely for the world premiere of the opera in
Rome. This was the last opera Vinci composed before his death, and also considered to be his masterpiece, and is known among baroque opera enthusiasts for its
florid vocal lines and taxing tessituras. It premiered during the carnival season on 4 February 1730 at the Teatro delle Dame in Rome. As women were banned from
the opera stage in Rome in the 18th century, all the female roles in the original production were taken up by castrati. However, subsequent 18th-century
productions outside Rome included women in the cast.
</item 35>

<item 36>
Battle of Balanjar (650s)
The Battle of Balanjar was a battle that took place during the First Khazar-Arab War between the armies of the Khazar Khaganate and the Caliphate, whose
commanding general was Abd ar-Rahman ibn Rabiah.
</item 36>

<item 37>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 37>

<item 38>
Banquo
Lord Banquo , the Thane of Lochaber, is a character in William Shakespeare's 1606 play "Macbeth". In the play, he is at first an ally to Macbeth (both are
generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will not
be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 38>

<item 39>
The Scourge of the Light
The Scourge of the Light is the ninth studio album by American power metal band Jag Panzer. It was released on February 28, 2011 through Steamhammer Records.
Two weeks after its release, The Scourge of the Light placed at No. 117 on the Billboard New Artist Chart, making the album Jag Panzer's most successful to
date.
</item 39>

<item 40>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 40>

<item 41>
Late Middle Ages
The main representatives of the new style, often referred to as ars nova as opposed to the ars antiqua, were the composers Philippe de Vitry and Guillaume de
Machaut. In Italy, where the Provençal troubadours had also found refuge, the corresponding period goes under the name of trecento, and the leading composers
were Giovanni da Cascia, Jacopo da Bologna and Francesco Landini. Prominent reformer of Orthodox Church music from the first half of 14th century was John
Kukuzelis; he also introduced a system of notation widely used in the Balkans in the following centuries.
</item 41>

<item 42>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or simply the Plague, was one of the most devastating pandemics in human history, resulting
in the deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in
several forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects
on the course of European history.
</item 42>

<item 43>
Armenia
Turkish authorities deny the genocide took place to this day. The Armenian Genocide is acknowledged to have been one of the first modern genocides. According to
the research conducted by Arnold J. Toynbee, an estimated 600,000 Armenians died during deportation from 1915–16). This figure, however, accounts for solely the
first year of the Genocide and does not take into account those who died or were killed after the report was compiled on the 24th May 1916. The International
Association of Genocide Scholars places the death toll at "more than a million". The total number of people killed has been most widely estimated at between 1
and 1.5 million.
</item 43>

<item 44>
The Merchant of Venice
The Merchant of Venice is a 16th - century play by William Shakespeare in which a merchant in Venice must default on a large loan provided by an abused Jewish
moneylender. It is believed to have been written between 1596 and 1599. Though classified as a comedy in the First Folio and sharing certain aspects with
Shakespeare's other romantic comedies, the play is perhaps most remembered for its dramatic scenes, and it is best known for Shylock and the famous ``Hath not a
Jew eyes? ''speech. Also notable is Portia's speech about`` the quality of mercy''. Critic Harold Bloom listed it among Shakespeare's great comedies.
</item 44>

<item 45>
Hatef Esfahani
Hatef Esfahani was born in Isfahan (Esfahan), a central province of Iran, and most likely he died there in 1783. (Some documents also indicate that he died in
1777). Hatef's date of birth is unknown. He was contemporary to at least seven rulers of Iran, namely Shah Rukh of Persia (ruled 1748–1796), Karim Khan Zand (r.
1760–1779), Abolfath Khan, Mohammad Ali Khan, Sadiq Khan Zand, and Ali Murad Khan (all from Zand dynasty who ruled 1779–1785), and Agha Mohammad Khan, the
founder of Qajar dynasty (r. 1781–1797). He studied mathematics, medicine, philosophy, literature, and foreign languages (Turkish and Arabic). He had a son and
a daughter. His daughter, named Beygom, married poet Mirza Ali Akbar Naziri.
</item 45>

<item 46>
Northern Seven Years' War
Later that summer, the Russians invaded Memel with 75,000 troops. Memel had one of the strongest fortresses in Prussia. However, after five days of artillery
bombardment the Russian army was able to storm it. The Russians then used Memel as a base to invade East Prussia and defeated a smaller Prussian force in the
fiercely contested Battle of Gross-Jägersdorf on 30 August 1757. However, it was not yet able to take Königsberg and retreated soon afterward. Still, it was a
new threat to Prussia. Not only was Frederick forced to break off his invasion of Bohemia, he was now forced to withdraw further into Prussian-controlled
territory. His defeats on the battlefield brought still more opportunist nations into the war. Sweden declared war on Prussia and invaded Pomerania with 17,000
men. Sweden felt this small army was all that was needed to occupy Pomerania and felt the Swedish army would not need to engage with the Prussians because the
Prussians were occupied on so many other fronts.
</item 46>

<item 47>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 47>

<item 48>
Scanderbeg (opera)
Scanderbeg (; RV 732) is an opera ("dramma per musica") in three acts composed by Antonio Vivaldi to an Italian libretto by Antonio Salvi. It was first
performed at the Teatro della Pergola in Florence on 22 June 1718 to mark the re-opening of the theatre to public performances. While the libretto has been
preserved, only fragments of the original score remain.
</item 48>

<item 49>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 49>

<item 50>
List of state leaders in 1616
Lutheran Administrator of the Prince - Bishopric (1607 -- 1634) Ottoman (Turkish) Empire -- Ahmed I, Ottoman Sultan (1603 -- 1617) Poland - Sigismund III Vasa,
King of Poland (1587 -- 1632) Russia - Michael I, Tsar of Russia (1613 -- 1645) Kingdom of Scotland -- James VI (1587 -- 1625) Kingdom of Spain and Kingdom of
Portugal and the Algarves -- Philip III of Spain and II of Portugal (1598 -- 1621) Sweden - Gustavus Adolphus (1611 -- 1632) United Provinces Estates of
Friesland, Groningen, Guelders, Holland, Overijssel, Utrecht, Zeeland (1581 -- 1795) Stadtholder - Maurice of Nassau, Prince of Orange, Stadtholder of Gelre,
Holland, Overijssel, Utrecht and Zeeland (1585 -- 1625) Grand Pensionary of Holland - Johan van Oldenbarnevelt (1586 -- 1619) Republic of Venice -- Giovanni
Bembo,
</item 50>

<item 51>
Siege of Jerusalem (636–637)
In 634, Abu Bakr died and was succeeded by Umar, who continued his own war of conquest. In May 636, Emperor Heraclius launched a major expedition to regain the
lost territory, but his army was defeated decisively at the Battle of Yarmouk in August 636. Thereafter, Abu Ubaidah, the Muslim commander - in - chief of the
Rashidun army in Syria, held a council of war in early October 636 to discuss future plans. Opinions of objectives varied between the coastal city of Caesarea
and Jerusalem. Abu Ubaidah could see the importance of both these cities, which had resisted all Muslim attempts at capture. Unable to decide on the matter, he
wrote to Caliph Umar for instructions. In his reply, the caliph ordered them to capture the latter. Accordingly, Abu Ubaidah marched towards Jerusalem from
Jabiya, with Khalid ibn Walid and his mobile guard leading the advance. The Muslims arrived at Jerusalem around early November, and the Byzantine garrison
withdrew into the fortified city.
</item 51>

<item 52>
Avicenna
Avicenna was born c. 980 in Afšana, a village near Bukhara (in present-day Uzbekistan), the capital of the Samanids, a Persian dynasty in Central Asia and
Greater Khorasan. His mother, named Setareh, was from Bukhara; his father, Abdullah, was a respected Ismaili scholar from Balkh, an important town of the
Samanid Empire, in what is today Balkh Province, Afghanistan, although this is not universally agreed upon. His father worked in the government of Samanid in
the village Kharmasain, a Sunni regional power. After five years, his younger brother, Mahmoud, was born. Avicenna first began to learn the Quran and literature
in such a way that when he was ten years old he had essentially learned all of them.
</item 52>

<item 53>
Black Death
Other forms of plague have been implicated by modern scientists. The modern bubonic plague has a mortality rate of 30–75% and symptoms including fever of 38–41
°C (100–106 °F), headaches, painful aching joints, nausea and vomiting, and a general feeling of malaise. Left untreated, of those that contract the bubonic
plague, 80 percent die within eight days. Pneumonic plague has a mortality rate of 90 to 95 percent. Symptoms include fever, cough, and blood-tinged sputum. As
the disease progresses, sputum becomes free flowing and bright red. Septicemic plague is the least common of the three forms, with a mortality rate near 100%.
Symptoms are high fevers and purple skin patches (purpura due to disseminated intravascular coagulation). In cases of pneumonic and particularly septicemic
plague, the progress of the disease is so rapid that there would often be no time for the development of the enlarged lymph nodes that were noted as buboes.
</item 53>

<item 54>
Le calife de Bagdad
Le calife de Bagdad ("The Caliph of Baghdad") is an "opéra comique" in one act by the French composer François-Adrien Boieldieu with a libretto by Claude Godard
d'Aucourt de Saint-Just. It was first performed at the Opéra-Comique, Paris on 16 September 1800 and soon became highly popular throughout Europe. It was
Boieldieu's first major triumph. One member of the audience who was less impressed was the noted composer Luigi Cherubini who reproached Boieldieu, "Aren't you
ashamed of such a great success, and doing so little to deserve it?" Boieldieu immediately applied to Cherubini for lessons in compositional techniques.
</item 54>

<item 55>
Middle Ages
As Western Europe witnessed the formation of new kingdoms, the Eastern Roman Empire remained intact and experienced an economic revival that lasted into the
early 7th century. There were fewer invasions of the eastern section of the empire; most occurred in the Balkans. Peace with Persia, the traditional enemy of
Rome, lasted throughout most of the 5th century. The Eastern Empire was marked by closer relations between the political state and Christian Church, with
doctrinal matters assuming an importance in eastern politics that they did not have in Western Europe. Legal developments included the codification of Roman
law; the first effort—the Theodosian Code—was completed in 438. Under Emperor Justinian (r. 527–565), another compilation took place—the Corpus Juris Civilis.
Justinian also oversaw the construction of the Hagia Sophia in Constantinople and the reconquest of North Africa from the Vandals and Italy from the Ostrogoths,
under Belisarius (d. 565). The conquest of Italy was not complete, as a deadly outbreak of plague in 542 led to the rest of Justinian's reign concentrating on
defensive measures rather than further conquests.
</item 55>

<item 56>
Black Death
The historian Francis Aidan Gasquet wrote about the 'Great Pestilence' in 1893 and suggested that "it would appear to be some form of the ordinary Eastern or
bubonic plague". He was able to adopt the epidemiology of the bubonic plague for the Black Death for the second edition in 1908, implicating rats and fleas in
the process, and his interpretation was widely accepted for other ancient and medieval epidemics, such as the Justinian plague that was prevalent in the Eastern
Roman Empire from 541 to 700 CE.
</item 56>

<item 57>
Black Death
It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of
reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary
by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually
extrapolated from figures from the clergy.
</item 57>

<item 58>
Rebellion of the Alpujarras (1499–1501)
The Rebellion of the Alpujarras (1499–1501) was a series of uprisings by the Muslim population of the Kingdom of Granada, Crown of Castile (formerly, the
Emirate of Granada) against their Catholic rulers. They began in 1499 in the city of Granada in response to mass forced conversion of the Muslim population to
the Catholic faith, which were perceived as violations of the 1491 Treaty of Granada. The uprising in the city quickly died down, but it was followed by more
serious revolts in the nearby mountainous area of the Alpujarras. The Catholic forces, on some occasions led personally by King Ferdinand, succeeded in
suppressing the revolts and inflicted severe punishment on the Muslim population.
</item 58>

<item 59>
Late Middle Ages
At the end of the 15th century the Ottoman Empire advanced all over Southeastern Europe, eventually conquering the Byzantine Empire and extending control over
the Balkan states. Hungary was the last bastion of the Latin Christian world in the East, and fought to keep its rule over a period of two centuries. After the
tragic death of the young king Vladislaus I of Hungary during the Battle of Varna in 1444 against the Ottomans, the Kingdom was placed in the hands of count
John Hunyadi, who became Hungary's regent-governor (1446–1453). Hunyadi was considered one of the most relevant military figures of the 15th century: Pope Pius
II awarded him the title of Athleta Christi or Champion of Christ for being the only hope of resisting the Ottomans from advancing to Central and Western
Europe.
</item 59>

<item 60>
Black Death
Epidemics that may have included plague killed an estimated 25 million Chinese and other Asians during the 15 years before it reached Constantinople in 1347.
</item 60>

<item 61>
Black Death
In 1348, the plague spread so rapidly that before any physicians or government authorities had time to reflect upon its origins, about a third of the European
population had already perished. In crowded cities, it was not uncommon for as much as 50% of the population to die. The disease bypassed some areas, and the
most isolated areas were less vulnerable to contagion. Monks and priests were especially hard hit since they cared for victims of the Black Death.
</item 61>

<item 62>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene (Banquet Scene), causing Macbeth to react with alarm during a public feast.
</item 62>

<item 63>
Xhelal Bey Zogu
Prince Xhelal Bey Zogu (14 May 1881 in Castle Burgajet, Ottoman Empire – 26 February 1944 in Turkey) was a son of Xhemal Pasha Zogu ( 1860–1911) and Melek Zogu
(1860–1884). As Xhemal's eldest son, Zogu was expected to be selected over his half-brother Zog of Albania to lead the family and to inherit his hereditary
responsibilities as Governor of Mati; however, for unknown reasons, he was passed over. Prince Xhelal's "Bey" title derives from the Turkish title applied to
leaders or rulers during the Ottoman Empire with variations including Beyg, Begum, Bygjymi.
</item 63>

<item 64>
Hellenistic period
Antigonus II, a student of Zeno of Citium, spent most of his rule defending Macedon against Epirus and cementing Macedonian power in Greece, first against the
Athenians in the Chremonidean War, and then against the Achaean League of Aratus of Sicyon. Under the Antigonids, Macedonia was often short on funds, the
Pangaeum mines were no longer as productive as under Philip II, the wealth from Alexander's campaigns had been used up and the countryside pillaged by the
Gallic invasion. A large number of the Macedonian population had also been resettled abroad by Alexander or had chosen to emigrate to the new eastern Greek
cities. Up to two thirds of the population emigrated, and the Macedonian army could only count on a levy of 25,000 men, a significantly smaller force than under
Philip II.
</item 64>

<item 65>
Middle Ages
The Islamic conquests reached their peak in the mid-8th century. The defeat of Muslim forces at the Battle of Poitiers in 732 led to the reconquest of southern
France by the Franks, but the main reason for the halt of Islamic growth in Europe was the overthrow of the Umayyad dynasty and its replacement by the Abbasid
dynasty. The Abbasids moved their capital to Baghdad and were more concerned with the Middle East than Europe, losing control of sections of the Muslim lands.
Umayyad descendants took over the Iberian Peninsula, the Aghlabids controlled North Africa, and the Tulunids became rulers of Egypt. By the middle of the 8th
century, new trading patterns were emerging in the Mediterranean; trade between the Franks and the Arabs replaced the old Roman patterns of trade. Franks traded
timber, furs, swords and slaves in return for silks and other fabrics, spices, and precious metals from the Arabs.
</item 65>

<item 66>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 66>

<item 67>
Stracimir Zavidović
In 1166 Stefan Nemanja overthrew Tihomir in a coup and had him and his brothers, Stracimir and Miroslav, expelled to Byzantium in 1167/1168. Stefan Nemanja
defeated Tihomir and his Byzantine army. Tihomir drowned in a river and the other brothers were stripped of their titles, with Nemanja becoming ruler of All
Serbia. He pardoned his brothers and Stracimir continued to rule his lands. When Stefan Nemanja besieged and retook control of Duklja in the 1180s, Stracimir
and Miroslav attacked the forces of Doclean ruler and kinsman Mihailo.
</item 67>

<item 68>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 68>

<item 69>
Johann Grabbe
A child prodigy, he became a member of the Bückeburg Court choir at 11, learned the organ from Cornelius Conradus, succeeded him as organist, and was then, like
Heinrich Schütz, awarded a scholarship to study with Giovanni Gabrieli in Venice. While there, Grabbe published his "Primo libro" of madrigals as his graduation
thesis.
</item 69>

<item 70>
List of state leaders in 1616
Kingdom of Denmark -- Christian IV (1588 -- 1648) Duchy of Schleswig -- Christian IV (1588 -- 1648) and John Adolphus (1590 -- 1616) in condominial rule
Christian IV (1588 -- 1648) and Frederick III (1616 -- 1659) in condominial rule England - James I, King of England (1603 -- 1625) France - Louis XIII, King of
France (1610 -- 1643) Holy Roman Empire -- Matthias, Holy Roman Emperor (1612 -- 1619) Bremen, Prince - Archbishopric -- John Frederick, Lutheran Administrator
of the Prince - Archbishopric (1596 -- 1634) Holstein, Duchy -- Christian IV (1588 -- 1648) and John Adolphus (1590 -- 1616) in condominial rule Christian IV
(1588 -- 1648) and Frederick III (1616 -- 1659) in condominial rule Prince - Bishopric of Lübeck -- John Frederick,
</item 70>

<item 71>
Siege of Genoa (1800)
During the Siege of Genoa (6 April – 4 June 1800) the Austrians besieged and captured Genoa. However, this was a pyrrhic victory as the smaller French force at
Genoa under André Masséna had diverted enough Austrian troops to enable Napoleon to win the Battle of Marengo and defeat the Austrians.
</item 71>

<item 72>
Black Death
The plague theory was first significantly challenged by the work of British bacteriologist J. F. D. Shrewsbury in 1970, who noted that the reported rates of
mortality in rural areas during the 14th-century pandemic were inconsistent with the modern bubonic plague, leading him to conclude that contemporary accounts
were exaggerations. In 1984 zoologist Graham Twigg produced the first major work to challenge the bubonic plague theory directly, and his doubts about the
identity of the Black Death have been taken up by a number of authors, including Samuel K. Cohn, Jr. (2002), David Herlihy (1997), and Susan Scott and
Christopher Duncan (2001).
</item 72>

<item 73>
Palermo
The city was founded in 734 BC by the Phoenicians as Ziz ('flower'). Palermo then became a possession of Carthage, before becoming part of the Roman Republic,
the Roman Empire and eventually part of the Byzantine Empire, for over a thousand years. The Greeks named the city Panormus meaning 'complete port'. From 831 to
1072 the city was under Arab rule during the Emirate of Sicily when the city first became a capital. The Arabs shifted the Greek name into Balarm, the root for
Palermo's present-day name. Following the Norman reconquest, Palermo became the capital of a new kingdom (from 1130 to 1816), the Kingdom of Sicily and the
capital of the Holy Roman Empire under Frederick II Holy Roman Emperor and Conrad IV of Germany, King of the Romans. Eventually Sicily would be united with the
Kingdom of Naples to form the Kingdom of the Two Sicilies until the Italian unification of 1860.
</item 73>

<item 74>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 74>

<item 75>
Annibale Bergonzoli
Annibale Bergonzoli (1 November 1884 – 31 July 1973), nicknamed ""barba elettrica"", "Electric Whiskers", was an Italian Lieutenant General who served during
World War I, the Spanish Civil War and World War II. In 1940 he commanded the defences of Bardia, Libya. In February 1941, after the disastrous Battle of Beda
Fomm, Bergonzoli surrendered to Australian forces. He was held as a prisoner in India and the USA before being repatriated to Italy. Bergonzoli settled in his
birthplace, Cannobio, and died there in 1973.
</item 75>

<item 76>
Black Death
The plague disease, caused by Yersinia pestis, is enzootic (commonly present) in populations of fleas carried by ground rodents, including marmots, in various
areas including Central Asia, Kurdistan, Western Asia, Northern India and Uganda. Due to climate change in Asia, rodents began to flee the dried out grasslands
to more populated areas, spreading the disease. Nestorian graves dating to 1338 -- 1339 near Lake Issyk Kul in Kyrgyzstan have inscriptions referring to plague
and are thought by many epidemiologists to mark the outbreak of the epidemic, from which it could easily have spread to China and India. In October 2010,
medical geneticists suggested that all three of the great waves of the plague originated in China. In China, the 13th - century Mongol conquest caused a decline
in farming and trading. However, economic recovery had been observed at the beginning of the 14th century. In the 1330s, a large number of natural disasters and
plagues led to widespread famine, starting in 1331, with a deadly plague arriving soon after.
</item 76>

<item 77>
The Black Death (novel)
The Black Death is a Gothic novel by author Basil Copper. It was originally announced for publication by Arkham House but was ultimately published by Fedogan &
Bremer in 1992 in an edition of 1,000 copies of which 100 were numbered and signed by the author and illustrator.
</item 77>

<item 78>
Frédéric Chopin
At the funeral of the tenor Adolphe Nourrit in Paris in 1839, Chopin made a rare appearance at the organ, playing a transcription of Franz Schubert's lied Die
Gestirne. On 26 July 1840 Chopin and Sand were present at the dress rehearsal of Berlioz's Grande symphonie funèbre et triomphale, composed to commemorate the
tenth anniversary of the July Revolution. Chopin was reportedly unimpressed with the composition.
</item 78>

<item 79>
Middle Ages
Jewish communities were expelled from England in 1290 and from France in 1306. Although some were allowed back into France, most were not, and many Jews
emigrated eastwards, settling in Poland and Hungary. The Jews were expelled from Spain in 1492, and dispersed to Turkey, France, Italy, and Holland. The rise of
banking in Italy during the 13th century continued throughout the 14th century, fuelled partly by the increasing warfare of the period and the needs of the
papacy to move money between kingdoms. Many banking firms loaned money to royalty, at great risk, as some were bankrupted when kings defaulted on their
loans.[AE]
</item 79>

<item 80>
Battle of Alexandria
The Battle of Alexandria or Battle of Canope, fought on 21 March 1801 between the French army under General Menou and the British expeditionary corps under Sir
Ralph Abercromby, took place near the ruins of Nicopolis, on the narrow spit of land between the sea and Lake Abukir, along which the British troops had
advanced towards Alexandria after the actions of Abukir on 8 March and Mandora on 13 March.
</item 80>

<item 81>
Black Death
The Black Death is thought to have originated in the arid plains of Central Asia, where it then travelled along the Silk Road, reaching Crimea by 1343. From
there, it was most likely carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships. Spreading throughout the
Mediterranean and Europe, the Black Death is estimated to have killed 30 -- 60% of Europe's total population. In total, the plague may have reduced the world
population from an estimated 450 million down to 350 -- 375 million in the 14th century. The world population as a whole did not recover to pre-plague levels
until the 17th century. The plague recurred occasionally in Europe until the 19th century.
</item 81>

<item 82>
Consequences of the Black Death
Consequences of the Black Death included a series of religious, social, and economic upheavals, which had profound effects on the course of European history.
The Black Death was one of the most devastating pandemics in human history, peaking in Europe between 1347 and 1350 with 30% to 65% of the population killed. It
reduced world population from an estimated 450 million to between 350 and 375 million. It took 80 and in some areas more than 150 years for Europe's population
to recover.
</item 82>

<item 83>
Griselda (A. Scarlatti)
Griselda is an opera seria in three acts by the Italian composer Alessandro Scarlatti, the last of Scarlatti’s operas to survive completely today. The libretto
is by Apostolo Zeno, with revisions by an anonymous author. Zeno wrote his work in 1701 and it had already been set by Pollarolo and Antonio Maria Bononcini
(Albinoni, Giovanni Bononcini and Vivaldi would later produce versions). It is based on the story of Patient Griselda from Boccaccio's "Decameron". Scarlatti's
opera was first performed at the Teatro Capranica, Rome in January, 1721 with an all-male cast (five castratos and a tenor).
</item 83>

<item 84>
Tunisia
Numerous civilizations and peoples have invaded, migrated to, or have been assimilated into the population over the millennia, with influences of population
from Phoenicians/Carthaginians, Romans, Vandals, Arabs, Spaniards, Ottoman Turks and Janissaries, and French. There was a continuing inflow of nomadic Arab
tribes from Arabia.After the Reconquista and expulsion of non-Christians and Moriscos from Spain, many Spanish Muslims and Jews also arrived. According to
Matthew Carr, "As many as eighty thousand Moriscos settled in Tunisia, most of them in and around the capital, Tunis, which still contains a quarter known as
Zuqaq al-Andalus, or Andalusia Alley."
</item 84>

<item 85>
Peter Strudel
In 1726, however, a re-establishment took place through Jakob van Schuppen as "K.k. Hofacademie of the painters, sculptor and architecture", which still exists.
Peter Strudel is considered as a founder of the oldest art academy of central Europe, the Academy of Fine Arts Vienna. One year before the death of Strudel, the
"Strudelhof" included a plague house, where those afflicted by the epidemic were treated and quarantined.
</item 85>

<item 86>
Battle of Callinicum
The Battle of Callinicum took place on Easter Saturday, 19 April 531 AD, between the armies of the Byzantine Empire under Belisarius and a Sasanian cavalry
force under Azarethes. After a defeat at the Battle of Dara, the Sasanians moved to invade Syria in an attempt to turn the tide of the war. Belisarius' rapid
response foiled the plan, and his troops pushed the Persians to the edge of Syria through maneuvering before forcing a battle in which the Sasanians proved to
be the pyrrhic victors.
</item 86>

<item 87>
Paris
Romantic-era composers (in Paris) include Hector Berlioz (La Symphonie fantastique), Charles Gounod (Faust), Camille Saint-Saëns (Samson et Delilah), Léo
Delibes (Lakmé) and Jules Massenet (Thaïs), among others. Georges Bizet's Carmen premiered 3 March 1875. Carmen has since become one of the most popular and
frequently-performed operas in the classical canon; Impressionist composers Claude Debussy ((La Mer) and Maurice Ravel (Boléro) also made significant
contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms. Foreign-born composers have made their homes
in Paris and have made significant contributions both with their works and their influence. They include Frédéric Chopin (Poland), Franz Liszt (Hungary),
Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
</item 87>

<item 88>
Paris
In the late 12th-century, a school of polyphony was established at the Notre-Dame. A group of Parisian aristocrats, known as Trouvères, became known for their
poetry and songs. Troubadors were also popular. During the reign of Francois I, the lute became popular in the French court, and a national musical printing
house was established. During the Renaissance era, the French Boleroroyals "disported themselves in masques, ballets, allegorical dances, recitals, and opera
and comedy". Baroque-era composers include Jean-Baptiste Lully, Jean-Philippe Rameau, and François Couperin and were popular. The Conservatoire de Musique de
Paris was founded in 1795. By 1870, Paris had become an important centre for symphony, ballet and operatic music.
</item 88>

<item 89>
Middle Ages
The Late Middle Ages was marked by difficulties and calamities including famine, plague, and war, which significantly diminished the population of Europe;
between 1347 and 1350, the Black Death killed about a third of Europeans. Controversy, heresy, and schism within the Church paralleled the interstate conflict,
civil strife, and peasant revolts that occurred in the kingdoms. Cultural and technological developments transformed European society, concluding the Late
Middle Ages and beginning the early modern period.
</item 89>

<item 90>
Ernest G. McClain
Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for
his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical
texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian
Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries.
McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic,
music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and
Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides
much of the missing mathematical detail for what scholars often call the Music of the Spheres.
</item 90>

<item 91>
La Silvia
La Silvia (RV 734) is an "dramma pastorale per musica" in three acts by Antonio Vivaldi to an Italian libretto by Enrico Bissari. It was first performed on 28
August 1721 at the Teatro Regio Ducale in Milan on the occasion of the birthday celebrations of the Austrian Empress Elisabeth Christine, wife of Emperor
Charles VI of Austria.
</item 91>

<item 92>
History of Europe
The Late Middle Ages spanned the 14th and early 15th centuries. Around 1300, centuries of European prosperity and growth came to a halt. A series of famines and
plagues, such as the Great Famine of 1315–1317 and the Black Death, killed people in a matter of days, reducing the population of some areas by half as many
survivors fled. Kishlansky reports:
</item 92>

<item 93>
Black Death in England
The Black Death was a bubonic plague pandemic, which reached England in June 1348. It was the first and most severe manifestation of the Second Pandemic, caused
by Yersinia pestis bacteria. The term ``Black Death ''was not used until the late 17th century.
</item 93>

<item 94>
Middle Ages
At the emperor's death, the Byzantines had control of most of Italy, North Africa, and a small foothold in southern Spain. Justinian's reconquests have been
criticised by historians for overextending his realm and setting the stage for the Muslim conquests, but many of the difficulties faced by Justinian's
successors were due not just to over-taxation to pay for his wars but to the essentially civilian nature of the empire, which made raising troops difficult.
</item 94>

<item 95>
Orlando furioso (Vivaldi, 1714)
Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly
related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been
very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore,
Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
</item 95>

<item 96>
Indigenous peoples of the Americas
Various theories for the decline of the Native American populations emphasize epidemic diseases, conflicts with Europeans, and conflicts among warring tribes.
Scholars now believe that, among the various contributing factors, epidemic disease was the overwhelming cause of the population decline of the American
natives. Some believe that after first contacts with Europeans and Africans, Old World diseases caused the death of 90 to 95% of the native population of the
New World in the following 150 years. Smallpox killed up to one third of the native population of Hispaniola in 1518. By killing the Incan ruler Huayna Capac,
smallpox caused the Inca Civil War. Smallpox was only the first epidemic. Typhus (probably) in 1546, influenza and smallpox together in 1558, smallpox again in
1589, diphtheria in 1614, measles in 1618—all ravaged the remains of Inca culture.
</item 96>

<item 97>
Alexandria Bucephalous
Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the
Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus
had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards,
suggesting it was intended as a center of commerce.
</item 97>

<item 98>
Slavko Šurdonja
Slavko Šurdonja (1 October 1912 in Sušak – 8 January 1943 in Belgrade) was a Croatian, Yugoslav international, football player.
</item 98>

<item 99>
Christian Ackermann
Christian Ackermann was born in Königsberg. He worked in Riga, Stockholm, and Gdańsk, before becoming active in Tallinn from about 1672 until his death in 1710.
In 1675, Ackermann moved to Tallinn and acquired his own workshop. He probably died either in 1710 or a short time later from plague.
</item 99>

<item 100>
Battle of Szikszó
The Battle of Szikszó was fought in October 1588 between the Kingdom of Hungary and the Ottoman Empire as part of the Long War. The Hungarian forces were fewer
in number, but were victorious over the Ottomans. This unexpected victory was even mentioned by Emperor Rudolf decades after the battle. It was one of the most
glorious Hungarian victories in the post-Mohács period.
</item 100>
=== END ITEM id=22d67f10d1d39f43 ===
