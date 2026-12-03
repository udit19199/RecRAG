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

=== ITEM id=86791ba233b1fdff ===
Gold sentences and facts:
Sentence 0: The Crucifixion is a life sized painting by the Venetian artist Titian, completed in 1558 and presently hanging in the sanctuary of the church of San Domenico, Ancona. Jesus Christ is shown crucified, with Saint Mary and Saint John standing either side of the cross in the "Stabat Mater" tradition. The kneeling figure is of Saint Dominic. The canvas was completed during Titian's fifth decade of painting, and is one of the works marking a shift toward his extensive exploration of tragedy and human suffering.
  Fact 0.0: The Crucifixion is a life sized painting by the Venetian artist Titian.
  Fact 0.1: The Crucifixion was completed in 1558.
  Fact 0.2: The Crucifixion is presently hanging in the sanctuary of the church of San Domenico, Ancona.
  Fact 0.3: In The Crucifixion, Jesus Christ is shown crucified.
  Fact 0.4: In The Crucifixion, Saint Mary and Saint John stand either side of the cross in the 'Stabat Mater' tradition.
  Fact 0.5: The kneeling figure in The Crucifixion is Saint Dominic.
  Fact 0.6: The canvas of The Crucifixion was completed during Titian's fifth decade of painting.
  Fact 0.7: The Crucifixion is one of the works marking a shift toward Titian's extensive exploration of tragedy and human suffering.
Sentence 1: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 1.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 1.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 1.2: The Black Death ravaged Europe for three years before it continued on into Russia.
  Fact 1.3: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 1.4: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 1.5: The London plague epidemics reduced London's population by 10 to 30% during those years.
  Fact 1.6: Over 10% of Amsterdam's population died in 1623–25.
  Fact 1.7: Over 10% of Amsterdam's population died in 1635–36, 1655, and 1664.
  Fact 1.8: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 1.9: The plague of 1576–77 killed 50,000 in Venice.
  Fact 1.10: The plague of 1576–77 in Venice killed almost a third of the population.
  Fact 1.11: Late outbreaks in central Europe included the Italian Plague of 1629–1631.
  Fact 1.12: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 1.13: Late outbreaks in central Europe included the Great Plague of Vienna in 1679.
  Fact 1.14: Over 60% of Norway's population died in 1348–50.
  Fact 1.15: The last plague outbreak ravaged Oslo in 1654.
Sentence 2: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 2.0: The Martyrdom of Saint Lawrence is a 1558 painting by Titian.
  Fact 2.1: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 2.2: The Martyrdom of Saint Lawrence impressed Philip II of Spain.
  Fact 2.3: Philip II of Spain commissioned a second version of The Martyrdom of Saint Lawrence in 1567.
  Fact 2.4: The second version was commissioned for the basilica at El Escorial.

Retrieved items:
<item 1>
History of Europe
The Late Middle Ages spanned the 14th and early 15th centuries. Around 1300, centuries of European prosperity and growth came to a halt. A series of famines and
plagues, such as the Great Famine of 1315–1317 and the Black Death, killed people in a matter of days, reducing the population of some areas by half as many
survivors fled. Kishlansky reports:
</item 1>

<item 2>
History of the Rosary
From the 16th to the early 20th century, the structure of the rosary remained essentially unchanged. There were 15 mysteries, one for each of the 15 decades. In
the 20th century the addition of the Fatima Prayer to the end of each decade became popular. After Vatican Council II, Msgr. Annibale Bugnini, architect of the
liturgical reform, proposed further changes to the structure of the Rosary, but Pope Paul VI refused to implement the proposal on the grounds that changing such
a well - established and popular devotion would unsettle the piety of the faithful and show a lack of reverence for an ancient practice. There were thus no
other changes until 2002 when John Paul II instituted five new Luminous Mysteries. In the 17th century, the Rosary began to appear as an element in key pieces
of Roman Catholic Marian art. Key examples include Murrillo's Madonna with the Rosary at the Museo del Prado in Spain, and the statue of Madonna with Rosary at
the church of San Nazaro Maggiore in Milan.
</item 2>

<item 3>
The Martyrdom of Saint Lawrence (Titian)
The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned
a second version in 1567 for the basilica at El Escorial.
</item 3>

<item 4>
Live by the sword, die by the sword
The saying appears in the Latin Bible in the Gospel of Matthew, chapter 26, verse 52. an unnamed follower of Jesus draws his sword and cuts off the ear of a
servant of the high priest. Jesus then says to him: Converte gladium tuum in locum suum. Omnes enim, qui acceperint gladium, gladio peribunt. (``Return your
sword to its place, for all who will take up the sword, will die by the sword. '') The phrase in the Greek original version of the Gospel is πάντες γὰρ οἱ
λαβόντες μάχαιραν ἐν μαχαίρῃ ἀπολοῦνται.
</item 4>

<item 5>
Crucifixion of Jesus
The assumption of the use of a two-beamed cross does not determine the number of nails used in the crucifixion and some theories suggest three nails while
others suggest four nails. However, throughout history larger numbers of nails have been hypothesized, at times as high as 14 nails. These variations are also
present in the artistic depictions of the crucifixion. In the Western Church, before the Renaissance usually four nails would be depicted, with the feet side by
side. After the Renaissance most depictions use three nails, with one foot placed on the other. Nails are almost always depicted in art, although Romans
sometimes just tied the victims to the cross. The tradition also carries to Christian emblems, e.g. the Jesuits use three nails under the IHS monogram and a
cross to symbolize the crucifixion.
</item 5>

<item 6>
Black Death
In addition to arguing that the rat population was insufficient to account for a bubonic plague pandemic, sceptics of the bubonic plague theory point out that
the symptoms of the Black Death are not unique (and arguably in some accounts may differ from bubonic plague); that transference via fleas in goods was likely
to be of marginal significance; and that the DNA results may be flawed and might not have been repeated elsewhere, despite extensive samples from other mass
graves. Other arguments include the lack of accounts of the death of rats before outbreaks of plague between the 14th and 17th centuries; temperatures that are
too cold in northern Europe for the survival of fleas; that, despite primitive transport systems, the spread of the Black Death was much faster than that of
modern bubonic plague; that mortality rates of the Black Death appear to be very high; that, while modern bubonic plague is largely endemic as a rural disease,
the Black Death indiscriminately struck urban and rural areas; and that the pattern of the Black Death, with major outbreaks in the same areas separated by 5 to
15 years, differs from modern bubonic plague—which often becomes endemic for decades with annual flare-ups.
</item 6>

<item 7>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 7>

<item 8>
The Entombment (Titian, 1559)
The Entombment is a 1559 painting by Titian, commissioned by Philip II of Spain. In this painting, Tizian uses the mature style characterized by the use of
broad brushwork and brilliant colours. The figure holding Christ body is Nicodemus, the Jewish elder that secretly visited Jesus at night to learn about his
teachings. The figure of Nicodemus bears the traits of the artist himself. This could have been inspired by Michelangelo's idea in his unfinished Pietà from
1550, depicting himself as Nicodemus, supporting the body of Christ displayed in the Cathedral in Florence. The stone sarcophagus where Christ body is placed is
decorated with depictions of Cain and Abel and the Sacrifice of Isaac - themes that according to the Christian faith predicted the sacrifice of Jesus.
</item 8>

<item 9>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 9>

<item 10>
Crucifixion of Jesus
Paul's Christology has a specific focus on the death and resurrection of Jesus. For Paul, the crucifixion of Jesus is directly related to his resurrection and
the term "the cross of Christ" used in Galatians 6:12 may be viewed as his abbreviation of the message of the gospels. For Paul, the crucifixion of Jesus was
not an isolated event in history, but a cosmic event with significant eschatological consequences, as in 1 Corinthians 2:8. In the Pauline view, Jesus, obedient
to the point of death (Philippians 2:8) died "at the right time" (Romans 4:25) based on the plan of God. For Paul the "power of the cross" is not separable from
the Resurrection of Jesus.
</item 10>

<item 11>
The Vision of Constantine (Bernini)
The Vision of Constantine is an equestrian sculpture by the Italian artist Gian Lorenzo Bernini, located in the Scala Regia by St. Peter's Basilica in Vatican
City. Originally commissioned as a free standing work of art within St. Peter's itself, the sculpture was finally unveiled in 1670 as an integral part of the
Scala Regia - Bernini's redesigned stairway between St. Peter's Basilica and the Vatican Palace. Unlike other large works by Bernini, art historians have
suggested that this work was almost entirely undertaken by him - no other sculptors have been recorded as receiving payment. Bernini's overall fee was 7,000
Roman scudi.
</item 11>

<item 12>
Middle Ages
Jewish communities were expelled from England in 1290 and from France in 1306. Although some were allowed back into France, most were not, and many Jews
emigrated eastwards, settling in Poland and Hungary. The Jews were expelled from Spain in 1492, and dispersed to Turkey, France, Italy, and Holland. The rise of
banking in Italy during the 13th century continued throughout the 14th century, fuelled partly by the increasing warfare of the period and the needs of the
papacy to move money between kingdoms. Many banking firms loaned money to royalty, at great risk, as some were bankrupted when kings defaulted on their
loans.[AE]
</item 12>

<item 13>
Mosaic
Later fresco replaced the more labor-intensive technique of mosaic in Western-Europe, although mosaics were sometimes used as decoration on medieval cathedrals.
The Royal Basilica of the Hungarian kings in Székesfehérvár (Alba Regia) had a mosaic decoration in the apse. It was probably a work of Venetian or Ravennese
craftsmen, executed in the first decades of the 11th century. The mosaic was almost totally destroyed together with the basilica in the 17th century. The Golden
Gate of the St. Vitus Cathedral in Prague got its name from the golden 14th-century mosaic of the Last Judgement above the portal. It was executed by Venetian
craftsmen.
</item 13>

<item 14>
History of Rome
At the peak of Roman imperial power in the 2nd century, the population of the city numbered about a million people, a size that it never attained again until
its becoming the capital of the Republic of Italy in 1946; close to three percent of the population of the empire lived within its limits. Following the Crisis
of the Third Century and the transfer of the imperial capital to Constantinople in AD 330, Rome entered a period of gradual decline.
</item 14>

<item 15>
Christ on the Cross
Christ on the Cross, Christ between the two murderers or Le Coup de Lance is a 1620 painting of the Crucifixion of Jesus by Peter Paul Rubens, originally
intended for the Convent of the Friars Minor. It is now in the Koninklijnk Museum voor Schone Kunsten in Antwerp.
</item 15>

<item 16>
Griselda (A. Scarlatti)
Griselda is an opera seria in three acts by the Italian composer Alessandro Scarlatti, the last of Scarlatti’s operas to survive completely today. The libretto
is by Apostolo Zeno, with revisions by an anonymous author. Zeno wrote his work in 1701 and it had already been set by Pollarolo and Antonio Maria Bononcini
(Albinoni, Giovanni Bononcini and Vivaldi would later produce versions). It is based on the story of Patient Griselda from Boccaccio's "Decameron". Scarlatti's
opera was first performed at the Teatro Capranica, Rome in January, 1721 with an all-male cast (five castratos and a tenor).
</item 16>

<item 17>
Altar (Bible)
Altars (Hebrew: מזבח ‎ ‎, mizbeaḥ, ``a place of slaughter or sacrifice '') in the Hebrew Bible were typically made of earth (Exodus 20: 24) or unwrought stone
(20: 25). Altars were generally erected in conspicuous places (Genesis 22: 9; Ezekiel 6: 3; 2 Kings 23: 12; 16: 4; 23: 8) The first altar recorded in the Hebrew
Bible is that erected by Noah (Genesis 8: 20). Altars were erected by Abraham (Genesis 12: 7; 13: 4; 22: 9), by Isaac (Genesis 26: 25), by Jacob (33: 20; 35: 1
- 3), and by Moses (Exodus 17: 15, Adonai - nissi).
</item 17>

<item 18>
Statue of Pope Clement X
The Statue of Pope Clement X is one of the final sculptural works executed by the Italian artist Gian Lorenzo Bernini. It depicts Pope Clement X in the act of
benediction, and is housed in the Galleria Nazionale d'Arte Antica in the Palazzo Barberini, Rome.
</item 18>

<item 19>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 19>

<item 20>
777 (number)
Christian denominations consider seven to be a holy number because Genesis says that God rested on the 7th day and man was created on the 6th day. Because God
rested on the 7th day, that is the reason for the observance of the Hebrew Sabbath on the last day of the week. The 7th day of the week is indicated on the
Hebrew Lunar calendar containing 13 months of four weeks each. According to the American publication, the Orthodox Study Bible, 777 represents the threefold
perfection of the Trinity. The number 777, as triple 7, can be contrasted against triple 6, for the Number of the Beast as 666 (rather than variant 616).
</item 20>

<item 21>
Hellenistic period
Between 301 and 219 BCE the Ptolemies ruled Judea in relative peace, and Jews often found themselves working in the Ptolemaic administration and army, which led
to the rise of a Hellenized Jewish elite class (e.g. the Tobiads). The wars of Antiochus III brought the region into the Seleucid empire; Jerusalem fell to his
control in 198 and the Temple was repaired and provided with money and tribute. Antiochus IV Epiphanes sacked Jerusalem and looted the Temple in 169 BCE after
disturbances in Judea during his abortive invasion of Egypt. Antiochus then banned key Jewish religious rites and traditions in Judea. He may have been
attempting to Hellenize the region and unify his empire and the Jewish resistance to this eventually led to an escalation of violence. Whatever the case,
tensions between pro and anti-Seleucid Jewish factions led to the 174–135 BCE Maccabean Revolt of Judas Maccabeus (whose victory is celebrated in the Jewish
festival of Hanukkah).
</item 21>

<item 22>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 22>

<item 23>
Acral necrosis
Acral necrosis is a symptom common in bubonic plague. The striking black discoloration of skin and tissue, primarily on the extremities (``acral ''), is
commonly thought to have given rise to the name`` Black Death,'' associated both with the disease and the pandemic which occurred in the 14th century. The term
in fact came from the figural sense of ``black '', that is ghastly, lugubrious or dreadful.
</item 23>

<item 24>
Middle Ages
The ecclesiastical structure of the Roman Empire survived the movements and invasions in the west mostly intact, but the papacy was little regarded, and few of
the western bishops looked to the bishop of Rome for religious or political leadership. Many of the popes prior to 750 were more concerned with Byzantine
affairs and eastern theological controversies. The register, or archived copies of the letters, of Pope Gregory the Great (pope 590–604) survived, and of those
more than 850 letters, the vast majority were concerned with affairs in Italy or Constantinople. The only part of Western Europe where the papacy had influence
was Britain, where Gregory had sent the Gregorian mission in 597 to convert the Anglo-Saxons to Christianity. Irish missionaries were most active in Western
Europe between the 5th and the 7th centuries, going first to England and Scotland and then on to the continent. Under such monks as Columba (d. 597) and
Columbanus (d. 615), they founded monasteries, taught in Latin and Greek, and authored secular and religious works.
</item 24>

<item 25>
Thomas Trantino
Thomas Trantino (born February 11, 1938) is an American convicted murderer who was sentenced to life in prison for the execution style shooting deaths in 1963
of two police officers in Lodi, New Jersey. He was sentenced to death by electrocution, which was commuted to life in prison after the death penalty was
abolished in the 1970s. This began a long battle for parole, which continued until his release from prison in 2002.
</item 25>

<item 26>
The Black Death (novel)
The Black Death is a Gothic novel by author Basil Copper. It was originally announced for publication by Arkham House but was ultimately published by Fedogan &
Bremer in 1992 in an edition of 1,000 copies of which 100 were numbered and signed by the author and illustrator.
</item 26>

<item 27>
Anno Domini
This calendar era is based on the traditionally reckoned year of the conception or birth of Jesus of Nazareth, with AD counting years from the start of this
epoch, and BC denoting years before the start of the era. There is no year zero in this scheme, so the year AD 1 immediately follows the year 1 BC. This dating
system was devised in 525 by Dionysius Exiguus of Scythia Minor, but was not widely used until after 800.
</item 27>

<item 28>
San Francesco al Prato Resurrection
The San Francesco al Prato Resurrection is a painting by the Italian Renaissance painter Pietro Perugino, dating to c. 1499. It is housed in the Pinacoteca
Vaticana, Rome.
</item 28>

<item 29>
Black Death
The plague theory was first significantly challenged by the work of British bacteriologist J. F. D. Shrewsbury in 1970, who noted that the reported rates of
mortality in rural areas during the 14th-century pandemic were inconsistent with the modern bubonic plague, leading him to conclude that contemporary accounts
were exaggerations. In 1984 zoologist Graham Twigg produced the first major work to challenge the bubonic plague theory directly, and his doubts about the
identity of the Black Death have been taken up by a number of authors, including Samuel K. Cohn, Jr. (2002), David Herlihy (1997), and Susan Scott and
Christopher Duncan (2001).
</item 29>

<item 30>
Black Death
In 1348, the plague spread so rapidly that before any physicians or government authorities had time to reflect upon its origins, about a third of the European
population had already perished. In crowded cities, it was not uncommon for as much as 50% of the population to die. The disease bypassed some areas, and the
most isolated areas were less vulnerable to contagion. Monks and priests were especially hard hit since they cared for victims of the Black Death.
</item 30>

<item 31>
The Crucifixion of St Julia
The Crucifixion of St Julia is a triptych by the Dutch painter Hieronymus Bosch. Like many Bosch paintings, the date of this work was long disputed, until
dendochronologic analysis assigned it to around 1497. It is housed at the Palazzo Ducale in Venice.
</item 31>

<item 32>
Frédéric Chopin
Chopin's tombstone, featuring the muse of music, Euterpe, weeping over a broken lyre, was designed and sculpted by Clésinger. The expenses of the funeral and
monument, amounting to 5,000 francs, were covered by Jane Stirling, who also paid for the return of the composer's sister Ludwika to Warsaw. Ludwika took
Chopin's heart in an urn, preserved in alcohol, back to Poland in 1850.[n 9] She also took a collection of two hundred letters from Sand to Chopin; after 1851
these were returned to Sand, who seems to have destroyed them.
</item 32>

<item 33>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 33>

<item 34>
Barnabas
Although the date, place, and circumstances of his death are historically unverifiable, Christian tradition holds that Barnabas was martyred at Salamis, Cyprus,
in 61 AD. He is traditionally identified as the founder of the Cypriot Orthodox Church. The feast day of Barnabas is celebrated on June 11.
</item 34>

<item 35>
Mosaic
In the following century Ravenna, the capital of the Western Roman Empire, became the center of late Roman mosaic art (see details in Ravenna section). Milan
also served as the capital of the western empire in the 4th century. In the St Aquilinus Chapel of the Basilica of San Lorenzo, mosaics executed in the late 4th
and early 5th centuries depict Christ with the Apostles and the Abduction of Elijah; these mosaics are outstanding for their bright colors, naturalism and
adherence to the classical canons of order and proportion. The surviving apse mosaic of the Basilica of Sant'Ambrogio, which shows Christ enthroned between
Saint Gervasius and Saint Protasius and angels before a golden background date back to the 5th and to the 8th century, although it was restored many times
later. The baptistery of the basilica, which was demolished in the 15th century, had a vault covered with gold-leaf tesserae, large quantities of which were
found when the site was excavated.
</item 35>

<item 36>
Paris
By the end of the Western Roman Empire, the town was known simply as Parisius in Latin and Paris in French. Christianity was introduced in the middle of the 3rd
century AD. According to tradition, it was brought by Saint Denis, the first Bishop of Paris. When he refused to renounce his faith, he was beheaded on the hill
which became known as the "Mountain of Martyrs" (Mons Martyrum), eventually "Montmartre". His burial place became an important religious shrine; the Basilica of
Saint-Denis was built there and became the burial place of the French Kings.
</item 36>

<item 37>
Census of Quirinius
The Census of Quirinius was a census of Judea taken by Publius Sulpicius Quirinius, Roman governor of Syria, upon the imposition of direct Roman rule in 6 CE.
The Gospel of Luke uses it as the narrative means to establish the birth of Jesus (), but places it within the reign of Herod the Great, who died 9 years
earlier. No satisfactory explanation of the contradiction seems possible, and most scholars think that the author of the gospel made an error.
</item 37>

<item 38>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 38>

<item 39>
Muslim world
Dante Alighieri's Divine Comedy, derived features of and episodes about Bolgia from Arabic works on Islamic eschatology: the Hadith and the Kitab al-Miraj
(translated into Latin in 1264 or shortly before as Liber Scale Machometi) concerning the ascension to Heaven of Muhammad, and the spiritual writings of Ibn
Arabi. The Moors also had a noticeable influence on the works of George Peele and William Shakespeare. Some of their works featured Moorish characters, such as
Peele's The Battle of Alcazar and Shakespeare's The Merchant of Venice, Titus Andronicus and Othello, which featured a Moorish Othello as its title character.
These works are said to have been inspired by several Moorish delegations from Morocco to Elizabethan England at the beginning of the 17th century.
</item 39>

<item 40>
Modern history
It is possible that around 62 million people died in the war; estimates vary greatly. About 60% of all casualties were civilians, who died as a result of
disease, starvation, genocide (in particular, the Holocaust), and aerial bombing. The former Soviet Union and China suffered the most casualties. Estimates
place deaths in the Soviet Union at around 23 million, while China suffered about 10 million. No country lost a greater portion of its population than Poland:
approximately 5.6 million, or 16%, of its pre-war population of 34.8 million died.
</item 40>

<item 41>
Pope Paul VI
In December 2013, Vatican officials approved a supposed miracle that was attributed to the intercession of the late pontiff which was the curing of an unborn
child in California, U.S.A in the 1990s. It was expected that Pope Francis would approve the miracle in the near future, thus, warranting the beatification of
the late pontiff. In February 2014, it was reported that the consulting Vatican theologians to the Congregation for the Causes of Saints recognized the miracle
attributed to the late pontiff.
</item 41>

<item 42>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 42>

<item 43>
Indigenous peoples of the Americas
Various theories for the decline of the Native American populations emphasize epidemic diseases, conflicts with Europeans, and conflicts among warring tribes.
Scholars now believe that, among the various contributing factors, epidemic disease was the overwhelming cause of the population decline of the American
natives. Some believe that after first contacts with Europeans and Africans, Old World diseases caused the death of 90 to 95% of the native population of the
New World in the following 150 years. Smallpox killed up to one third of the native population of Hispaniola in 1518. By killing the Incan ruler Huayna Capac,
smallpox caused the Inca Civil War. Smallpox was only the first epidemic. Typhus (probably) in 1546, influenza and smallpox together in 1558, smallpox again in
1589, diphtheria in 1614, measles in 1618—all ravaged the remains of Inca culture.
</item 43>

<item 44>
Egypt
Egypt also hosts an unknown number of refugees and asylum seekers, estimated to be between 500,000 and 3 million. There are some 70,000 Palestinian refugees,
and about 150,000 recently arrived Iraqi refugees, but the number of the largest group, the Sudanese, is contested.[nb 1] The once-vibrant and ancient Greek and
Jewish communities in Egypt have almost disappeared, with only a small number remaining in the country, but many Egyptian Jews visit on religious or other
occasions and tourism. Several important Jewish archaeological and historical sites are found in Cairo, Alexandria and other cities.
</item 44>

<item 45>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 45>

<item 46>
Black Death in England
The Black Death was a bubonic plague pandemic, which reached England in June 1348. It was the first and most severe manifestation of the Second Pandemic, caused
by Yersinia pestis bacteria. The term ``Black Death ''was not used until the late 17th century.
</item 46>

<item 47>
Consequences of the Black Death
Consequences of the Black Death included a series of religious, social, and economic upheavals, which had profound effects on the course of European history.
The Black Death was one of the most devastating pandemics in human history, peaking in Europe between 1347 and 1350 with 30% to 65% of the population killed. It
reduced world population from an estimated 450 million to between 350 and 375 million. It took 80 and in some areas more than 150 years for Europe's population
to recover.
</item 47>

<item 48>
Crucifixion of Jesus
The consensus of modern scholarship is that the New Testament accounts represent a crucifixion occurring on a Friday, but a Thursday or Wednesday crucifixion
have also been proposed. Some scholars explain a Thursday crucifixion based on a "double sabbath" caused by an extra Passover sabbath falling on Thursday dusk
to Friday afternoon, ahead of the normal weekly Sabbath. Some have argued that Jesus was crucified on Wednesday, not Friday, on the grounds of the mention of
"three days and three nights" in Matthew before his resurrection, celebrated on Sunday. Others have countered by saying that this ignores the Jewish idiom by
which a "day and night" may refer to any part of a 24-hour period, that the expression in Matthew is idiomatic, not a statement that Jesus was 72 hours in the
tomb, and that the many references to a resurrection on the third day do not require three literal nights.
</item 48>

<item 49>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 49>

<item 50>
Crucifixion of Jesus
An early non-Christian reference to the crucifixion of Jesus is likely to be Mara Bar-Serapion's letter to his son, written sometime after AD 73 but before the
3rd century AD. The letter includes no Christian themes and the author is presumed to be a pagan. The letter refers to the retributions that followed the unjust
treatment of three wise men: Socrates, Pythagoras, and "the wise king" of the Jews. Some scholars see little doubt that the reference to the execution of the
"king of the Jews" is about the crucifixion of Jesus, while others place less value in the letter, given the possible ambiguity in the reference.
</item 50>

<item 51>
Black Death
Epidemics that may have included plague killed an estimated 25 million Chinese and other Asians during the 15 years before it reached Constantinople in 1347.
</item 51>

<item 52>
Religion in ancient Rome
In 295, a certain Maximilian refused military service; in 298 Marcellus renounced his military oath. Both were executed for treason; both were Christians. At
some time around 302, a report of ominous haruspicy in Diocletian's domus and a subsequent (but undated) dictat of placatory sacrifice by the entire military
triggered a series of edicts against Christianity. The first (303 AD) "ordered the destruction of church buildings and Christian texts, forbade services to be
held, degraded ofﬁcials who were Christians, re-enslaved imperial freedmen who were Christians, and reduced the legal rights of all Christians... [Physical] or
capital punishments were not imposed on them" but soon after, several Christians suspected of attempted arson in the palace were executed. The second edict
threatened Christian priests with imprisonment and the third offered them freedom if they performed sacrifice. An edict of 304 enjoined universal sacrifice to
traditional gods, in terms that recall the Decian edict.
</item 52>

<item 53>
Punishment of the Sons of Corah
The Punishment of the Sons of Corah or Punishment of the Rebels is a fresco by the Italian Renaissance painter Sandro Botticelli, executed in 1480–1482 in the
Sistine Chapel, Rome.
</item 53>

<item 54>
Crucifixion of Jesus
In Mark 15:25 crucifixion takes place at the third hour (9 a.m.) and Jesus' death at the ninth hour (3 p.m.). However, in John 19:14 Jesus is still before
Pilate at the sixth hour. Scholars have presented a number of arguments to deal with the issue, some suggesting a reconciliation, e.g., based on the use of
Roman timekeeping in John but not in Mark, yet others have rejected the arguments. Several notable scholars have argued that the modern precision of marking the
time of day should not be read back into the gospel accounts, written at a time when no standardization of timepieces, or exact recording of hours and minutes
was available, and time was often approximated to the closest three-hour period.
</item 54>

<item 55>
Gaius Julius Priscus
Priscus was born in the Roman province of Syria, possibly in Damascus, son of a Julius Marinus a local Roman citizen, possibly of some importance. The name of
his mother is unknown, but his brother was Marcus Julius Philippus, later the Roman Emperor known as "Philip the Arab".
</item 55>

<item 56>
Monastery of the Virgins
The Monastery of the Virgins is a structure uncovered during Benjamin Mazar's excavations south of Jerusalem's Temple Mount. The large number of Christian
religious finds from the site have prompted its identification with a monastery described by a pilgrim, Theodosius the archdeacon, in his "De Situ Terrae
Sanctae", a work of the early 6th century. The building was constructed in the 4th century on the remains of an earlier Herodian building identified with the
Second Temple courthouse, and was destroyed during the Persian sack of Jerusalem in 614.
</item 56>

<item 57>
Black Death
The Black Death is thought to have originated in the arid plains of Central Asia, where it then travelled along the Silk Road, reaching Crimea by 1343. From
there, it was most likely carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships. Spreading throughout the
Mediterranean and Europe, the Black Death is estimated to have killed 30 -- 60% of Europe's total population. In total, the plague may have reduced the world
population from an estimated 450 million down to 350 -- 375 million in the 14th century. The world population as a whole did not recover to pre-plague levels
until the 17th century. The plague recurred occasionally in Europe until the 19th century.
</item 57>

<item 58>
Mosaic
In the small shrine of San Vittore in ciel d'oro, now a chapel of Sant'Ambrogio, every surface is covered with mosaics from the second half of the 5th century.
Saint Victor is depicted in the center of the golden dome, while figures of saints are shown on the walls before a blue background. The low spandrels give space
for the symbols of the four Evangelists.
</item 58>

<item 59>
Gregorian calendar
Easter was the Sunday after the 15th day of this moon, whose 14th day was allowed to precede the equinox. Where the two systems produced different dates there
was generally a compromise so that both churches were able to celebrate on the same day. By the 10th century all churches (except some on the eastern border of
the Byzantine Empire) had adopted the Alexandrian Easter, which still placed the vernal equinox on 21 March, although Bede had already noted its drift in 725—it
had drifted even further by the 16th century.
</item 59>

<item 60>
Julius Caesar's invasions of Britain
In the course of his Gallic Wars, Julius Caesar invaded Britain twice: in 55 and 54 BC. The first invasion, in late summer, was unsuccessful, gaining the Romans
little else besides a beachhead on the coast of Kent. The second invasion achieved more: the Romans installed a king, Mandubracius, who was friendly to Rome,
and they forced the submission of Mandubracius's rival, Cassivellaunus. No territory was conquered and held for Rome; instead, all Roman - occupied territory
was restored to the allied Trinovantes, along with the promised tribute of the other tribes in what is now eastern England.
</item 60>

<item 61>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 61>

<item 62>
Black Death
Other forms of plague have been implicated by modern scientists. The modern bubonic plague has a mortality rate of 30–75% and symptoms including fever of 38–41
°C (100–106 °F), headaches, painful aching joints, nausea and vomiting, and a general feeling of malaise. Left untreated, of those that contract the bubonic
plague, 80 percent die within eight days. Pneumonic plague has a mortality rate of 90 to 95 percent. Symptoms include fever, cough, and blood-tinged sputum. As
the disease progresses, sputum becomes free flowing and bright red. Septicemic plague is the least common of the three forms, with a mortality rate near 100%.
Symptoms are high fevers and purple skin patches (purpura due to disseminated intravascular coagulation). In cases of pneumonic and particularly septicemic
plague, the progress of the disease is so rapid that there would often be no time for the development of the enlarged lymph nodes that were noted as buboes.
</item 62>

<item 63>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 63>

<item 64>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 64>

<item 65>
Vincenzo Peruggia
Vincenzo Peruggia (October 8, 1881 -- October 8, 1925) was an Italian thief, most famous for stealing the Mona Lisa on 21 August 1911. Born in Dumenza, Varese,
Italy, he died in Saint - Maur - des - Fossés, France.
</item 65>

<item 66>
Comics
Outside of these genealogies, comics theorists and historians have seen precedents for comics in the Lascaux cave paintings in France (some of which appear to
be chronological sequences of images), Egyptian hieroglyphs, Trajan's Column in Rome, the 11th-century Norman Bayeux Tapestry, the 1370 bois Protat woodcut, the
15th-century Ars moriendi and block books, Michelangelo's The Last Judgment in the Sistine Chapel, and William Hogarth's 17th-century sequential engravings,
amongst others.[b]
</item 66>

<item 67>
Translation
One of the first recorded instances of translation in the West was the rendering of the Old Testament into Greek in the 3rd century BCE. The translation is
known as the "Septuagint", a name that refers to the seventy translators (seventy-two, in some versions) who were commissioned to translate the Bible at
Alexandria, Egypt. Each translator worked in solitary confinement in his own cell, and according to legend all seventy versions proved identical. The Septuagint
became the source text for later translations into many languages, including Latin, Coptic, Armenian and Georgian.
</item 67>

<item 68>
Black Death
It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of
reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary
by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually
extrapolated from figures from the clergy.
</item 68>

<item 69>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 69>

<item 70>
Giovanni Pisano
Born in Pisa, Giovanni Pisano was the son of the famous sculptor Nicola Pisano. He received his training in the workshop of his father and in 1265–1268 he
worked with his father on the pulpit in Siena Cathedral. His next major work with his father was the fountain "Fontana Maggiore" in Perugia (completed 1278).
Nicola Pisano is thought to have died either around 1278 or in 1284 when Giovanni took up residence in Siena. These first works were made in Nicola's style and
it is difficult to separate the contributions of the two artists. However the "Madonna with Child" can be attributed with certainty to Giovanni, showing a new
style with a certain familiarity between Mother and Child.
</item 70>

<item 71>
Guillotine
Laquiante, an officer of the Strasbourg criminal court, designed a beheading machine and employed Tobias Schmidt, a German engineer and harpsichord maker, to
construct a prototype. Antoine Louis is also credited with the design of the prototype. The memoirs of the official executioner claim that King Louis XVI (an
amateur locksmith) recommended that an oblique blade be used instead of a crescent blade, lest the blade not fit all necks (ironically, the king's own was
offered up discreetly as an example). The first execution by guillotine was performed on highwayman Nicolas Jacques Pelletier on 25 April 1792. He was executed
in front of what is now the city hall of Paris (Place de l'hôtel de ville). All citizens deemed guilty of a crime punishable by death were from then on executed
there, until the scaffold was moved on 21 August to the Place du Carrousel.
</item 71>

<item 72>
Johannes Schüssler
The first edition of any of the works of Josephus consists of the fourth-century Latin translation of The Jewish War ascribed to Rufinus, and the sixth-century
translation of the Jewish Antiquities made at the behest of Cassiodorus. Printed only 14 years after Gutenberg's Bible, it is the first dated book of the
printer J. Schüssler in Augsburg.
</item 72>

<item 73>
Twelve Days of Christmas
Twelve Days of Christmas The Adoration of the Magi. Fresco in the Lower Church of the Basilica of San Francesco d'Assisi in Assisi, Italy Observed by Christians
Type Christian Observances Varies by denomination, culture, and nation Date 25 December -- 5 January, inclusive Frequency annual Related to Christmas Day,
Christmastide, Twelfth Night, Epiphany, and Epiphanytide
</item 73>

<item 74>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 74>

<item 75>
St. Peter's Basilica
Old St. Peter's Basilica was the 4th - century church begun by the Emperor Constantine the Great between 319 and 333 AD. It was of typical basilical form, a
wide nave and two aisles on each side and an apsidal end, with the addition of a transept or bema, giving the building the shape of a tau cross. It was over
103.6 metres (340 ft) long, and the entrance was preceded by a large colonnaded atrium. This church had been built over the small shrine believed to mark the
burial place of St. Peter. It contained a very large number of burials and memorials, including those of most of the popes from St. Peter to the 15th century.
Like all of the earliest churches in Rome, both this church and its successor had the entrance to the east and the apse at the west end of the building. Since
the construction of the current basilica, the name Old St. Peter's Basilica has been used for its predecessor to distinguish the two buildings.
</item 75>

<item 76>
Religion in ancient Rome
In the wake of religious riots in Egypt, the emperor Decius decreed that all subjects of the Empire must actively seek to benefit the state through witnessed
and certified sacrifice to "ancestral gods" or suffer a penalty: only Jews were exempt. Decius' edict appealed to whatever common mos maiores might reunite a
politically and socially fractured Empire and its multitude of cults; no ancestral gods were specified by name. The fulfillment of sacrificial obligation by
loyal subjects would define them and their gods as Roman. Roman oaths of loyalty were traditionally collective; the Decian oath has been interpreted as a design
to root out individual subversives and suppress their cults, but apostasy was sought, rather than capital punishment. A year after its due deadline, the edict
expired.
</item 76>

<item 77>
Mary, mother of Jesus
Mary is also depicted as being present among the women at the crucifixion during the crucifixion standing near "the disciple whom Jesus loved" along with Mary
of Clopas and Mary Magdalene,[Jn 19:25-26] to which list Matthew 27:56 adds "the mother of the sons of Zebedee", presumably the Salome mentioned in Mark 15:40.
This representation is called a Stabat Mater. While not recorded in the Gospel accounts, Mary cradling the dead body of her son is a common motif in art, called
a "pietà" or "pity".
</item 77>

<item 78>
Svatopluk II
Svatopluk II or Svätopluk II (Latin: "Zentobolchus") was a member of the House of Mojmír and Prince in Moravia (maybe of Nitra) from 894 to 899, as which he
strove to control all of Great Moravia.
</item 78>

<item 79>
Gethsemane
Gethsemane (Greek: Γεθσημανή, Gethsemane; Hebrew: גת שמנים ‎, Gat Shmanim; Classical Syriac: ܓܕܣܡܢ ‎, Gaḏ Šmānê, lit. ``oil press '') is an urban garden at the
foot of the Mount of Olives in Jerusalem, most famous as the place where Jesus prayed and his disciples slept the night before his crucifixion; i.e. the site
recorded as where the agony in the garden took place.
</item 79>

<item 80>
Crucifixion (Titian)
The Crucifixion is a life sized painting by the Venetian artist Titian, completed in 1558 and presently hanging in the sanctuary of the church of San Domenico,
Ancona. Jesus Christ is shown crucified, with Saint Mary and Saint John standing either side of the cross in the "Stabat Mater" tradition. The kneeling figure
is of Saint Dominic. The canvas was completed during Titian's fifth decade of painting, and is one of the works marking a shift toward his extensive exploration
of tragedy and human suffering.
</item 80>

<item 81>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or simply the Plague, was one of the most devastating pandemics in human history, resulting
in the deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in
several forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects
on the course of European history.
</item 81>

<item 82>
Crucifixion of Jesus
The baptism of Jesus and his crucifixion are considered to be two historically certain facts about Jesus. James Dunn states that these "two facts in the life of
Jesus command almost universal assent" and "rank so high on the 'almost impossible to doubt or deny' scale of historical facts" that they are often the starting
points for the study of the historical Jesus. Bart Ehrman states that the crucifixion of Jesus on the orders of Pontius Pilate is the most certain element about
him. John Dominic Crossan states that the crucifixion of Jesus is as certain as any historical fact can be. Eddy and Boyd state that it is now "firmly
established" that there is non-Christian confirmation of the crucifixion of Jesus. Craig Blomberg states that most scholars in the third quest for the
historical Jesus consider the crucifixion indisputable. Christopher M. Tuckett states that, although the exact reasons for the death of Jesus are hard to
determine, one of the indisputable facts about him is that he was crucified.
</item 82>

<item 83>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 83>

<item 84>
Religion in ancient Rome
Livy presents these as signs of widespread failure in Roman religio. The major prodigies included the spontaneous combustion of weapons, the apparent shrinking
of the sun's disc, two moons in a daylit sky, a cosmic battle between sun and moon, a rain of red-hot stones, a bloody sweat on statues, and blood in fountains
and on ears of corn: all were expiated by sacrifice of "greater victims". The minor prodigies were less warlike but equally unnatural; sheep become goats, a hen
become a cock (and vice versa) – these were expiated with "lesser victims". The discovery of an androgynous four-year-old child was expiated by its drowning and
the holy procession of 27 virgins to the temple of Juno Regina, singing a hymn to avert disaster: a lightning strike during the hymn rehearsals required further
expiation. Religious restitution is proved only by Rome's victory.
</item 84>

<item 85>
Last Supper (del Castagno)
The Last Supper (1445–1450) is a fresco by the Italian Renaissance artist Andrea del Castagno, located in the refectory of the convent of Sant'Apollonia, now
the "Museo di Cenacolo di Sant'Apollonia", and accessed through a door on Via Ventisette Aprile at the corner with Santa Reparata, in Florence, region of
Tuscany. The painting depicts Jesus and the Apostles during the Last Supper, with Judas, unlike all the other apostles, sitting separately on the near side of
the table, as is common in depictions of the Last Supper in Christian art.
</item 85>

<item 86>
The Feast in the House of Levi
The Feast in the House of Levi or Christ in the House of Levi is a 1573 painting by Italian painter Paolo Veronese and one of the largest canvases of the 16th
century, measuring . It is now in the Gallerie dell'Accademia in Venice. It was painted by Veronese for the rear wall of the refectory of the Basilica di Santi
Giovanni e Paolo, a Dominican friary, as a "Last Supper", to replace an earlier work by Titian destroyed in the fire of 1571.
</item 86>

<item 87>
Psalter of Saint Louis
The Paris Psalter of St. Louis (Bibliothèque nationale de France MS Latin 10525) was made for Louis sometime between the death of his mother Blanche of Castile
in 1253 and his death in 1270. Done in the elaborate Rayonnant style and richly gilded, the manuscript contains 78 miniatures of Old Testament scenes starting
at the story of Cain and Abel and ending with the coronation of Saul, a calendar of feast days, prayers and the 150 psalms. The psalter is in excellent
condition and considered a relic of Louis IX, who was canonized in 1297.
</item 87>

<item 88>
The Last Supper (Leonardo)
Peter looks angry and is holding a knife pointed away from Christ, perhaps foreshadowing his violent reaction in Gethsemane during Jesus' arrest.
</item 88>

<item 89>
Middle Ages
The Late Middle Ages was marked by difficulties and calamities including famine, plague, and war, which significantly diminished the population of Europe;
between 1347 and 1350, the Black Death killed about a third of Europeans. Controversy, heresy, and schism within the Church paralleled the interstate conflict,
civil strife, and peasant revolts that occurred in the kingdoms. Cultural and technological developments transformed European society, concluding the Late
Middle Ages and beginning the early modern period.
</item 89>

<item 90>
Crucifixion of Jesus
Calvary as an English name for the place is derived from the Latin word for skull (calvaria), which is used in the Vulgate translation of "place of a skull",
the explanation given in all four Gospels of the Aramaic word Gûlgaltâ which was the name of the place where Jesus was crucified. The text does not indicate why
it was so designated, but several theories have been put forward. One is that as a place of public execution, Calvary may have been strewn with the skulls of
abandoned victims (which would be contrary to Jewish burial traditions, but not Roman). Another is that Calvary is named after a nearby cemetery (which is
consistent with both of the proposed modern sites). A third is that the name was derived from the physical contour, which would be more consistent with the
singular use of the word, i.e., the place of "a skull". While often referred to as "Mount Calvary", it was more likely a small hill or rocky knoll.
</item 90>

<item 91>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or the Plague, was one of the most devastating pandemics in human history, resulting in the
deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in several
forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects on the
course of European history.
</item 91>

<item 92>
Rondanini Pietà
The Rondanini Pietà is a marble sculpture that Michelangelo worked on from 1552 until the last days of his life, in 1564. Several sources indicate that there
were actually three versions, with this one being the last. The name Rondanini refers to the fact that the sculpture stood for centuries in the courtyard at the
Palazzo Rondanini in Rome. Certain sources point out that biographer Giorgio Vasari had referred to this Pietà in 1550, suggesting that the first version may
already have been underway at that time. The work is now in the Museum of Rondanini Pietà of Sforza Castle in Milan.
</item 92>

<item 93>
Early centers of Christianity
The Apostolic sees claim to have been founded by one or more of the apostles of Jesus, who are said to have dispersed from Jerusalem sometime after the
crucifixion of Jesus, c. 26 -- 36, perhaps following the Great Commission. Early Christians gathered in small private homes, known as house churches, but a
city's whole Christian community would also be called a church -- the Greek noun ἐκκλησία literally means assembly, gathering, or congregation but is translated
as church in most English translations of the New Testament.
</item 93>

<item 94>
Black Death
The plague disease, caused by Yersinia pestis, is enzootic (commonly present) in populations of fleas carried by ground rodents, including marmots, in various
areas including Central Asia, Kurdistan, Western Asia, Northern India and Uganda. Due to climate change in Asia, rodents began to flee the dried out grasslands
to more populated areas, spreading the disease. Nestorian graves dating to 1338 -- 1339 near Lake Issyk Kul in Kyrgyzstan have inscriptions referring to plague
and are thought by many epidemiologists to mark the outbreak of the epidemic, from which it could easily have spread to China and India. In October 2010,
medical geneticists suggested that all three of the great waves of the plague originated in China. In China, the 13th - century Mongol conquest caused a decline
in farming and trading. However, economic recovery had been observed at the beginning of the 14th century. In the 1330s, a large number of natural disasters and
plagues led to widespread famine, starting in 1331, with a deadly plague arriving soon after.
</item 94>

<item 95>
Hellenistic period
Modern interpretations see this period as a civil war between Hellenized and orthodox forms of Judaism. Out of this revolt was formed an independent Jewish
kingdom known as the Hasmonaean Dynasty, which lasted from 165 BCE to 63 BCE. The Hasmonean Dynasty eventually disintegrated in a civil war, which coincided
with civil wars in Rome. The last Hasmonean ruler, Antigonus II Mattathias, was captured by Herod and executed in 37 BCE. In spite of originally being a revolt
against Greek overlordship, the Hasmonean kingdom and also the Herodian kingdom which followed gradually became more and more hellenized. From 37 BCE to 6 CE,
the Herodian dynasty, Jewish-Roman client kings, ruled Judea. Herod the Great considerably enlarged the Temple (see Herod's Temple), making it one of the
largest religious structures in the world. The style of the enlarged temple and other Herodian architecture shows significant Hellenistic architectural
influence.
</item 95>

<item 96>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 96>

<item 97>
The Punishment of Tythus
The Punishment of Tythus is a mythological painting by Titian dating to 1549 and now in the Museo del Prado. It shows the punishment of the giant Tityos from
Greek mythology.
</item 97>

<item 98>
Black Death
The historian Francis Aidan Gasquet wrote about the 'Great Pestilence' in 1893 and suggested that "it would appear to be some form of the ordinary Eastern or
bubonic plague". He was able to adopt the epidemiology of the bubonic plague for the Black Death for the second edition in 1908, implicating rats and fleas in
the process, and his interpretation was widely accepted for other ancient and medieval epidemics, such as the Justinian plague that was prevalent in the Eastern
Roman Empire from 541 to 700 CE.
</item 98>

<item 99>
Black Death
Medical knowledge had stagnated during the Middle Ages. The most authoritative account at the time came from the medical faculty in Paris in a report to the
king of France that blamed the heavens, in the form of a conjunction of three planets in 1345 that caused a "great pestilence in the air". This report became
the first and most widely circulated of a series of plague tracts that sought to give advice to sufferers. That the plague was caused by bad air became the most
widely accepted theory. Today, this is known as the Miasma theory. The word 'plague' had no special significance at this time, and only the recurrence of
outbreaks during the Middle Ages gave it the name that has become the medical term.
</item 99>

<item 100>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 100>
=== END ITEM id=86791ba233b1fdff ===
