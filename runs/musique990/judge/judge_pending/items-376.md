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

=== ITEM id=d690796e2f3c6155 ===
Gold sentences and facts:
Sentence 0: The Apostolic sees claim to have been founded by one or more of the apostles of Jesus, who are said to have dispersed from Jerusalem sometime after the crucifixion of Jesus, c. 26 -- 36, perhaps following the Great Commission. Early Christians gathered in small private homes, known as house churches, but a city's whole Christian community would also be called a church -- the Greek noun ἐκκλησία literally means assembly, gathering, or congregation but is translated as church in most English translations of the New Testament.
  Fact 0.0: The Apostolic sees claim to have been founded by one or more of the apostles of Jesus.
  Fact 0.1: The apostles are said to have dispersed from Jerusalem sometime after the crucifixion of Jesus, c. 26 -- 36.
  Fact 0.2: The dispersal of the apostles perhaps followed the Great Commission.
  Fact 0.3: Early Christians gathered in small private homes, known as house churches.
  Fact 0.4: A city's whole Christian community would also be called a church.
  Fact 0.5: The Greek noun ἐκκλησία literally means assembly, gathering, or congregation.
  Fact 0.6: The Greek noun ἐκκλησία is translated as church in most English translations of the New Testament.
Sentence 1: Al - Aqsa Mosque (Arabic: المسجد الاقصى ‎ ‎ Al - Masjid al - 'Aqṣā, IPA: (ʔælˈmæsdʒɪd ælˈʔɑqsʕɑ) (listen), ``the Farthest Mosque ''), also known as Al - Aqsa and Bayt al - Maqdis, is the third holiest site in Islam and is located in the Old City of Jerusalem. Whilst the entire site on which the silver - domed mosque sits, along with the Dome of the Rock, seventeen gates, and four minarets, was itself historically known as the Al - Aqsa Mosque, today a narrower definition prevails, and the wider compound is usually referred to as al - Haram ash - Sharif (`` the Noble Sanctuary''), or the Temple Mount, the holiest site in Judaism. Muslims believe that Muhammad was transported from the Sacred Mosque in Mecca to al - Aqsa during the Night Journey. Islamic tradition holds that Muhammad led prayers towards this site until the seventeenth month after the emigration, when God directed him to turn towards the Kaaba.
  Fact 1.0: Al-Aqsa Mosque is also known as Al-Aqsa and Bayt al-Maqdis.
  Fact 1.1: The Arabic name of Al-Aqsa Mosque, المسجد الاقصى, means 'the Farthest Mosque'.
  Fact 1.2: Al-Aqsa Mosque is the third holiest site in Islam.
  Fact 1.3: Al-Aqsa Mosque is located in the Old City of Jerusalem.
  Fact 1.4: The entire site on which the silver-domed mosque sits, along with the Dome of the Rock, seventeen gates, and four minarets, was historically known as the Al-Aqsa Mosque.
  Fact 1.5: Today a narrower definition of Al-Aqsa Mosque prevails.
  Fact 1.6: The wider compound is usually referred to as al-Haram ash-Sharif (the Noble Sanctuary), or the Temple Mount.
  Fact 1.7: The Temple Mount is the holiest site in Judaism.
  Fact 1.8: Muslims believe that Muhammad was transported from the Sacred Mosque in Mecca to al-Aqsa during the Night Journey.
  Fact 1.9: Islamic tradition holds that Muhammad led prayers towards al-Aqsa until the seventeenth month after the emigration.
  Fact 1.10: Islamic tradition holds that God then directed Muhammad to turn towards the Kaaba.
Sentence 2: Vasilopita (, "Vasilópita", lit. '(St.) Basil-pie' or 'king pie', see below) is a New Year's Day bread or cake in Greece and many other areas in eastern Europe and the Balkans which contains a hidden coin or trinket which gives good luck to the receiver, like the Western European king cake. It is associated with Saint Basil's day, January 1, in most of Greece, but in some regions, the traditions surrounding a cake with a hidden coin are attached to Epiphany or to Christmas. It is made of a variety of dough, depending on regional and family tradition, including tsoureki. In some families, instead of dough, it is made from a custard base called galatopita (literally milk-pita). The pie is also known as Chronópita (Χρονόπιτα  χρόνος: "chrónos ⇨ time/year" + πίτα: "píta ⇨ pie"), meaning New Year's Pie.
  Fact 2.0: Vasilopita is a New Year's Day bread or cake in Greece and many other areas in eastern Europe and the Balkans.
  Fact 2.1: Vasilopita contains a hidden coin or trinket which gives good luck to the receiver.
  Fact 2.2: Vasilopita is like the Western European king cake.
  Fact 2.3: Vasilopita literally means '(St.) Basil-pie' or 'king pie'.
  Fact 2.4: Vasilopita is associated with Saint Basil's day, January 1, in most of Greece.
  Fact 2.5: In some regions, the traditions surrounding a cake with a hidden coin are attached to Epiphany or to Christmas.
  Fact 2.6: Vasilopita is made of a variety of dough, depending on regional and family tradition, including tsoureki.
  Fact 2.7: In some families, Vasilopita is made from a custard base called galatopita instead of dough.
  Fact 2.8: Galatopita literally means milk-pita.
  Fact 2.9: Vasilopita is also known as Chronópita.
  Fact 2.10: Chronópita combines 'chrónos' (time/year) and 'píta' (pie).
  Fact 2.11: Chronópita means New Year's Pie.

Retrieved items:
<item 1>
Christmas
Although the month and date of Jesus' birth are unknown, by the early - to - mid fourth century the Western Christian Church had placed Christmas on December
25, a date that was later adopted in the East. Today, most Christians celebrate on December 25 in the Gregorian calendar, which has been adopted almost
universally in the civil calendars used in countries throughout the world. However, some Eastern Christian Churches celebrate Christmas on December 25 of the
older Julian calendar, which currently corresponds to January 7 in the Gregorian calendar, the day after the Western Christian Church celebrates the Epiphany.
This is not a disagreement over the date of Christmas as such, but rather a preference of which calendar should be used to determine the day that is December
25. Moreover, for Christians, the belief that God came into the world in the form of man to atone for the sins of humanity, rather than the exact birth date, is
considered to be the primary purpose in celebrating Christmas.
</item 1>

<item 2>
Crucifixion of Jesus
Calvary as an English name for the place is derived from the Latin word for skull (calvaria), which is used in the Vulgate translation of "place of a skull",
the explanation given in all four Gospels of the Aramaic word Gûlgaltâ which was the name of the place where Jesus was crucified. The text does not indicate why
it was so designated, but several theories have been put forward. One is that as a place of public execution, Calvary may have been strewn with the skulls of
abandoned victims (which would be contrary to Jewish burial traditions, but not Roman). Another is that Calvary is named after a nearby cemetery (which is
consistent with both of the proposed modern sites). A third is that the name was derived from the physical contour, which would be more consistent with the
singular use of the word, i.e., the place of "a skull". While often referred to as "Mount Calvary", it was more likely a small hill or rocky knoll.
</item 2>

<item 3>
The Feast in the House of Levi
The Feast in the House of Levi or Christ in the House of Levi is a 1573 painting by Italian painter Paolo Veronese and one of the largest canvases of the 16th
century, measuring . It is now in the Gallerie dell'Accademia in Venice. It was painted by Veronese for the rear wall of the refectory of the Basilica di Santi
Giovanni e Paolo, a Dominican friary, as a "Last Supper", to replace an earlier work by Titian destroyed in the fire of 1571.
</item 3>

<item 4>
Đakovo Cathedral
The Đakovo Cathedral or Cathedral basilica of St. Peter () is the cathedral of the Roman Catholic Archdiocese of Đakovo-Osijek in Đakovo, Croatia.
</item 4>

<item 5>
Dome of the Rock
It was initially completed in 691 CE at the order of Umayyad Caliph Abd al - Malik during the Second Fitna, built on the site of the Roman temple of Jupiter
Capitolinus, which had in turn been built on the site of the Second Jewish Temple, destroyed during the Roman Siege of Jerusalem in 70 CE. The original dome
collapsed in 1015 and was rebuilt in 1022 -- 23. The Dome of the Rock is in its core one of the oldest extant works of Islamic architecture.
</item 5>

<item 6>
Sultan Ahmed Mosque
The Sultan Ahmed Mosque or Sultan Ahmet Mosque (Turkish: Sultan Ahmet Camii) is a historic mosque located in Istanbul, Turkey. A popular tourist site, the
Sultan Ahmed Mosque continues to function as a mosque today; men still kneel in prayer on the mosque's lush red carpet after the call to prayer. The Blue
Mosque, as it is popularly known, was constructed between 1609 and 1616 during the rule of Ahmed I. Its Külliye contains Ahmed's tomb, a madrasah and a hospice.
Hand - painted blue tiles adorn the mosque's interior walls, and at night the mosque is bathed in blue as lights frame the mosque's five main domes, six
minarets and eight secondary domes. It sits next to the Hagia Sophia, another popular tourist site.
</item 6>

<item 7>
Middle Ages
As Western Europe witnessed the formation of new kingdoms, the Eastern Roman Empire remained intact and experienced an economic revival that lasted into the
early 7th century. There were fewer invasions of the eastern section of the empire; most occurred in the Balkans. Peace with Persia, the traditional enemy of
Rome, lasted throughout most of the 5th century. The Eastern Empire was marked by closer relations between the political state and Christian Church, with
doctrinal matters assuming an importance in eastern politics that they did not have in Western Europe. Legal developments included the codification of Roman
law; the first effort—the Theodosian Code—was completed in 438. Under Emperor Justinian (r. 527–565), another compilation took place—the Corpus Juris Civilis.
Justinian also oversaw the construction of the Hagia Sophia in Constantinople and the reconquest of North Africa from the Vandals and Italy from the Ostrogoths,
under Belisarius (d. 565). The conquest of Italy was not complete, as a deadly outbreak of plague in 542 led to the rest of Justinian's reign concentrating on
defensive measures rather than further conquests.
</item 7>

<item 8>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 8>

<item 9>
Southern Europe
The predominant religion is southern Europe is Christianity. Christianity spread throughout Southern Europe during the Roman Empire, and Christianity was
adopted as the official religion of the Roman Empire in the year 380 AD. Due to the historical break of the Christian Church into the western half based in Rome
and the eastern half based in Constantinople, different branches of Christianity are prodominent in different parts of Europe. Christians in the western half of
Southern Europe — e.g., Portugal, Spain, Italy — are generally Roman Catholic. Christians in the eastern half of Southern Europe — e.g., Greece, Macedonia — are
generally Greek Orthodox.
</item 9>

<item 10>
History of Mexico City
At its height, just before the Spanish arrived, Tenochtitlan was the center of the vast Aztec Empire, stretching from the Atlantic to Pacific coasts and south
towards the Yucatán Peninsula and Oaxaca. With a vast income of tribute, Tenochtitlan grew to become one of the largest and richest urban areas in the world at
that time. The city had services and infrastructure that was unheard of in the rest of the world: potable water brought in by aqueducts, drainage systems and
wide, paved streets. Their markets boasted of products from nearly every part of Mesoamerica.
</item 10>

<item 11>
St. Peter's Basilica
Old St. Peter's Basilica was the 4th - century church begun by the Emperor Constantine the Great between 319 and 333 AD. It was of typical basilical form, a
wide nave and two aisles on each side and an apsidal end, with the addition of a transept or bema, giving the building the shape of a tau cross. It was over
103.6 metres (340 ft) long, and the entrance was preceded by a large colonnaded atrium. This church had been built over the small shrine believed to mark the
burial place of St. Peter. It contained a very large number of burials and memorials, including those of most of the popes from St. Peter to the 15th century.
Like all of the earliest churches in Rome, both this church and its successor had the entrance to the east and the apse at the west end of the building. Since
the construction of the current basilica, the name Old St. Peter's Basilica has been used for its predecessor to distinguish the two buildings.
</item 11>

<item 12>
Egypt
The Byzantines were able to regain control of the country after a brief Sasanian Persian invasion early in the 7th century amidst the Byzantine–Sasanian War of
602–628 during which they established a new short-lived province for ten years known as Sasanian Egypt, until 639–42, when Egypt was invaded and conquered by
the Islamic Empire by the Muslim Arabs. When they defeated the Byzantine Armies in Egypt, the Arabs brought Sunni Islam to the country. Early in this period,
Egyptians began to blend their new faith with indigenous beliefs and practices, leading to various Sufi orders that have flourished to this day. These earlier
rites had survived the period of Coptic Christianity.
</item 12>

<item 13>
Religion in ancient Rome
In 295, a certain Maximilian refused military service; in 298 Marcellus renounced his military oath. Both were executed for treason; both were Christians. At
some time around 302, a report of ominous haruspicy in Diocletian's domus and a subsequent (but undated) dictat of placatory sacrifice by the entire military
triggered a series of edicts against Christianity. The first (303 AD) "ordered the destruction of church buildings and Christian texts, forbade services to be
held, degraded ofﬁcials who were Christians, re-enslaved imperial freedmen who were Christians, and reduced the legal rights of all Christians... [Physical] or
capital punishments were not imposed on them" but soon after, several Christians suspected of attempted arson in the palace were executed. The second edict
threatened Christian priests with imprisonment and the third offered them freedom if they performed sacrifice. An edict of 304 enjoined universal sacrifice to
traditional gods, in terms that recall the Decian edict.
</item 13>

<item 14>
Mosaic
In the small shrine of San Vittore in ciel d'oro, now a chapel of Sant'Ambrogio, every surface is covered with mosaics from the second half of the 5th century.
Saint Victor is depicted in the center of the golden dome, while figures of saints are shown on the walls before a blue background. The low spandrels give space
for the symbols of the four Evangelists.
</item 14>

<item 15>
Heresy
Constantine the Great, who along with Licinius had decreed toleration of Christianity in the Roman Empire by what is commonly called the "Edict of Milan", and
was the first Roman Emperor baptized, set precedents for later policy. By Roman law the Emperor was Pontifex Maximus, the high priest of the College of Pontiffs
(Collegium Pontificum) of all recognized religions in ancient Rome. To put an end to the doctrinal debate initiated by Arius, Constantine called the first of
what would afterwards be called the ecumenical councils and then enforced orthodoxy by Imperial authority.
</item 15>

<item 16>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 16>

<item 17>
Codex Alexandrinus
The Codex Alexandrinus (London, British Library, MS Royal 1. D. V-VIII; Gregory-Aland no. A or 02, Soden δ 4) is a fifth-century manuscript of the Greek Bible,
containing the majority of the Septuagint and the New Testament. It is one of the four Great uncial codices. Along with the Codex Sinaiticus and the Vaticanus,
it is one of the earliest and most complete manuscripts of the Bible. Brian Walton assigned Alexandrinus the capital Latin letter A in the Polyglot Bible of
1657. This designation was maintained when the system was standardized by Wettstein in 1751. Thus, Alexandrinus held the first position in the manuscript list.
</item 17>

<item 18>
San Pietro a Ovile, Siena
San Pietro a Ovile is a medieval Roman Catholic church located in Via del Giglio in Siena, Region of Tuscany, Italy.
</item 18>

<item 19>
Mosaic
In the following century Ravenna, the capital of the Western Roman Empire, became the center of late Roman mosaic art (see details in Ravenna section). Milan
also served as the capital of the western empire in the 4th century. In the St Aquilinus Chapel of the Basilica of San Lorenzo, mosaics executed in the late 4th
and early 5th centuries depict Christ with the Apostles and the Abduction of Elijah; these mosaics are outstanding for their bright colors, naturalism and
adherence to the classical canons of order and proportion. The surviving apse mosaic of the Basilica of Sant'Ambrogio, which shows Christ enthroned between
Saint Gervasius and Saint Protasius and angels before a golden background date back to the 5th and to the 8th century, although it was restored many times
later. The baptistery of the basilica, which was demolished in the 15th century, had a vault covered with gold-leaf tesserae, large quantities of which were
found when the site was excavated.
</item 19>

<item 20>
The Entombment (Titian, 1559)
The Entombment is a 1559 painting by Titian, commissioned by Philip II of Spain. In this painting, Tizian uses the mature style characterized by the use of
broad brushwork and brilliant colours. The figure holding Christ body is Nicodemus, the Jewish elder that secretly visited Jesus at night to learn about his
teachings. The figure of Nicodemus bears the traits of the artist himself. This could have been inspired by Michelangelo's idea in his unfinished Pietà from
1550, depicting himself as Nicodemus, supporting the body of Christ displayed in the Cathedral in Florence. The stone sarcophagus where Christ body is placed is
decorated with depictions of Cain and Abel and the Sacrifice of Isaac - themes that according to the Christian faith predicted the sacrifice of Jesus.
</item 20>

<item 21>
Early centers of Christianity
The Apostolic sees claim to have been founded by one or more of the apostles of Jesus, who are said to have dispersed from Jerusalem sometime after the
crucifixion of Jesus, c. 26 -- 36, perhaps following the Great Commission. Early Christians gathered in small private homes, known as house churches, but a
city's whole Christian community would also be called a church -- the Greek noun ἐκκλησία literally means assembly, gathering, or congregation but is translated
as church in most English translations of the New Testament.
</item 21>

<item 22>
Foligno Cathedral
Foligno Cathedral () is a Roman Catholic cathedral situated on the Piazza della Repubblica in the center of Foligno, Italy. The cathedral, built on the site of
an earlier basilica, is dedicated to the patron saint of the city, the martyr Felician of Foligno (San Feliciano), who was buried here in 251 AD. It is the seat
of the Bishop of Foligno.
</item 22>

<item 23>
Mary, mother of Jesus
Orthodox Christianity includes a large number of traditions regarding the Ever Virgin Mary, the Theotokos. The Orthodox believe that she was and remained a
virgin before and after Christ's birth. The Theotokia (i.e., hymns to the Theotokos) are an essential part of the Divine Services in the Eastern Church and
their positioning within the liturgical sequence effectively places the Theotokos in the most prominent place after Christ. Within the Orthodox tradition, the
order of the saints begins with: The Theotokos, Angels, Prophets, Apostles, Fathers, Martyrs, etc. giving the Virgin Mary precedence over the angels. She is
also proclaimed as the "Lady of the Angels".
</item 23>

<item 24>
Albi Cathedral
The Cathedral Basilica of Saint Cecilia (French: "Basilique Cathédrale Sainte-Cécile d'Albi"), also known as Albi Cathedral, is the most important Catholic
building in Albi, France and is the seat of the Catholic Archbishop of Albi. First built as a fortress in the aftermath of the Albigensian Crusade; begun in
1282 and under construction for 200 years, it is claimed to be the largest brick building in the world.
</item 24>

<item 25>
Petro Sport Stadium
The Petrosport Stadium (, : Estad Petrosport) is a multi-use stadium with an all-seated capacity of 16,000 located in Cairo Governorate, Egypt. It was completed
in 2006. It is the home for ENPPI and other Petrol clubs in Egypt. Zamalek also play the majority of their home games at the Petrosport Stadium.
</item 25>

<item 26>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 26>

<item 27>
Mosque of al-Zahir Baybars
The Mosque of al-Zahir Baybars is a mosque built in Cairo, Egypt by the Mamluk Sultan al-Zahir Baybars al-Bunduqdari (r. 1260-1277).
</item 27>

<item 28>
Acts of the Apostles
Luke -- Acts is an attempt to answer a theological problem, namely how the Messiah of the Jews came to have an overwhelmingly non-Jewish church; the answer it
provides, and its central theme, is that the message of Christ was sent to the Gentiles because the Jews rejected it. Luke -- Acts can be also seen as a defense
of (or ``apology ''for) the Jesus movement addressed to the Jews: the bulk of the speeches and sermons in Acts are addressed to Jewish audiences, with the
Romans serving as external arbiters on disputes concerning Jewish customs and law. On the one hand Luke portrays the Christians as a sect of the Jews, and
therefore entitled to legal protection as a recognised religion; on the other, Luke seems unclear as to the future God intends for Jews and Christians,
celebrating the Jewishness of Jesus and his immediate followers while also stressing how the Jews had rejected God's promised Messiah.
</item 28>

<item 29>
Rosetta Stone
The stone, carved in black granodiorite during the Hellenistic period, is believed to have originally been displayed within a temple, possibly at nearby Sais.
It was probably moved during the early Christian or medieval period, and was eventually used as building material in the construction of Fort Julien near the
town of Rashid (Rosetta) in the Nile Delta. It was rediscovered there in July 1799 by a French soldier named Pierre - François Bouchard during the Napoleonic
campaign in Egypt. It was the first Ancient Egyptian bilingual text recovered in modern times, and it aroused widespread public interest with its potential to
decipher this previously untranslated hieroglyphic language. Lithographic copies and plaster casts began circulating among European museums and scholars.
Meanwhile, British troops defeated the French in Egypt in 1801, and the original stone came into British possession under the Capitulation of Alexandria and was
transported to London. It has been on public display at the British Museum almost continuously since 1802, and is the most - visited object there.
</item 29>

<item 30>
Religion in ancient Rome
In the wake of religious riots in Egypt, the emperor Decius decreed that all subjects of the Empire must actively seek to benefit the state through witnessed
and certified sacrifice to "ancestral gods" or suffer a penalty: only Jews were exempt. Decius' edict appealed to whatever common mos maiores might reunite a
politically and socially fractured Empire and its multitude of cults; no ancestral gods were specified by name. The fulfillment of sacrificial obligation by
loyal subjects would define them and their gods as Roman. Roman oaths of loyalty were traditionally collective; the Decian oath has been interpreted as a design
to root out individual subversives and suppress their cults, but apostasy was sought, rather than capital punishment. A year after its due deadline, the edict
expired.
</item 30>

<item 31>
Palermo
The city was founded in 734 BC by the Phoenicians as Ziz ('flower'). Palermo then became a possession of Carthage, before becoming part of the Roman Republic,
the Roman Empire and eventually part of the Byzantine Empire, for over a thousand years. The Greeks named the city Panormus meaning 'complete port'. From 831 to
1072 the city was under Arab rule during the Emirate of Sicily when the city first became a capital. The Arabs shifted the Greek name into Balarm, the root for
Palermo's present-day name. Following the Norman reconquest, Palermo became the capital of a new kingdom (from 1130 to 1816), the Kingdom of Sicily and the
capital of the Holy Roman Empire under Frederick II Holy Roman Emperor and Conrad IV of Germany, King of the Romans. Eventually Sicily would be united with the
Kingdom of Naples to form the Kingdom of the Two Sicilies until the Italian unification of 1860.
</item 31>

<item 32>
Al-Aqsa Mosque
Al - Aqsa Mosque (Arabic: المسجد الاقصى ‎ ‎ Al - Masjid al - 'Aqṣā, IPA: (ʔælˈmæsdʒɪd ælˈʔɑqsʕɑ) (listen), ``the Farthest Mosque ''), also known as Al - Aqsa
and Bayt al - Maqdis, is the third holiest site in Islam and is located in the Old City of Jerusalem. Whilst the entire site on which the silver - domed mosque
sits, along with the Dome of the Rock, seventeen gates, and four minarets, was itself historically known as the Al - Aqsa Mosque, today a narrower definition
prevails, and the wider compound is usually referred to as al - Haram ash - Sharif (`` the Noble Sanctuary''), or the Temple Mount, the holiest site in Judaism.
Muslims believe that Muhammad was transported from the Sacred Mosque in Mecca to al - Aqsa during the Night Journey.
</item 32>

<item 33>
Valens Aqueduct
The Valens Aqueduct ( or "Bozdoğan Kemeri", meaning "Aqueduct of the Grey Falcon"; , "Agōgós tou hýdatos", meaning simply "aqueduct") is a Roman aqueduct which
was the major water-providing system of the Eastern Roman capital of Constantinople (modern Istanbul, Turkey). Completed by Roman Emperor Valens in the late 4th
century AD, it was maintained and used by the Byzantines and later the Ottomans, and remains one of the most important landmarks of the city.
</item 33>

<item 34>
Egypt
Egypt has one of the longest histories of any modern country, arising in the tenth millennium BC as one of the world's first nation states. Considered a cradle
of civilisation, Ancient Egypt experienced some of the earliest developments of writing, agriculture, urbanisation, organised religion and central government.
Iconic monuments such as the Giza Necropolis and its Great Sphinx, as well the ruins of Memphis, Thebes, Karnak, and the Valley of the Kings, reflect this
legacy and remain a significant focus of archaeological study and popular interest worldwide. Egypt's rich cultural heritage is an integral part of its national
identity, having endured, and at times assimilated, various foreign influences, including Greek, Persian, Roman, Arab, Ottoman, and European. Although
Christianised in the first century of the Common Era, it was subsequently Islamised due to the Islamic conquests of the seventh century.
</item 34>

<item 35>
Pantheon, Rome
The Pantheon (/ ˈpænθiən / or US: / ˈpænθiɒn /; Latin: Pantheum, from Greek Πάνθειον Pantheion, ``(temple) of all the gods '') is a former Roman temple, now a
church, in Rome, Italy, on the site of an earlier temple commissioned by Marcus Agrippa during the reign of Augustus (27 BC -- 14 AD). The present building was
completed by the emperor Hadrian and probably dedicated about 126 AD. He retained Agrippa's original inscription, which has caused confusion over its date of
construction as the original Pantheon burned down, so it is not certain when the present one was built.
</item 35>

<item 36>
Paris
By the end of the Western Roman Empire, the town was known simply as Parisius in Latin and Paris in French. Christianity was introduced in the middle of the 3rd
century AD. According to tradition, it was brought by Saint Denis, the first Bishop of Paris. When he refused to renounce his faith, he was beheaded on the hill
which became known as the "Mountain of Martyrs" (Mons Martyrum), eventually "Montmartre". His burial place became an important religious shrine; the Basilica of
Saint-Denis was built there and became the burial place of the French Kings.
</item 36>

<item 37>
Palermo
As the Roman Empire was falling apart, Palermo fell under the control of several Germanic tribes. The first were the Vandals in 440 AD under the rule of their
king Geiseric. The Vandals had occupied all the Roman provinces in North Africa by 455 establishing themselves as a significant force. They acquired Corsica,
Sardinia and Sicily shortly afterwards. However, they soon lost these newly acquired possessions to the Ostrogoths. The Ostrogothic conquest under Theodoric the
Great began in 488; Theodoric supported Roman culture and government unlike the Germanic Goths. The Gothic War took place between the Ostrogoths and the Eastern
Roman Empire, also known as the Byzantine Empire. Sicily was the first part of Italy to be taken under control of General Belisarius who was commissioned by
Eastern Emperor. Justinian I solidified his rule in the following years.
</item 37>

<item 38>
Boston
Boston has been a noted religious center from its earliest days. The Roman Catholic Archdiocese of Boston serves nearly 300 parishes and is based in the
Cathedral of the Holy Cross (1875) in the South End, while the Episcopal Diocese of Massachusetts, with the Cathedral Church of St. Paul (1819) as its episcopal
seat, serves just under 200 congregations. Unitarian Universalism has its headquarters on Beacon Hill. The Christian Scientists are headquartered in Back Bay at
the Mother Church (1894). The oldest church in Boston is First Church in Boston, founded in 1630. King's Chapel, the city's first Anglican church, was founded
in 1686 and converted to Unitarianism in 1785. Other churches include Christ Church (better known as Old North Church, 1723), the oldest church building in the
city, Trinity Church (1733), Park Street Church (1809), Old South Church (1874), Jubilee Christian Church and Basilica and Shrine of Our Lady of Perpetual Help
on Mission Hill (1878).
</item 38>

<item 39>
Birmingham Alabama Temple
In 1998, when the LDS Church announced the intent to build a temple in Alabama two sites were originally considered. The first site revealed that the earth was
too unstable for construction of the necessary size. Obstacles also prevented the project from being built on the second site. Finally in April 1999, the LDS
Church selected a third site and decided that the temple would be built in the suburb of Gardendale where the church already owned property to build a
meetinghouse. The excess land proved an adequate size for one of the LDS Church's new smaller temples. From the groundbreaking to the dedication of the temple
took only eleven months.
</item 39>

<item 40>
Kashi Vishwanath Temple
The temple has been referred to in Hindu scriptures for a very long time as a central part of worship in the Shaiva philosophy. It has been destroyed and
re-constructed a number of times in history. The last structure was demolished by Aurangzeb, the sixth Mughal emperor who constructed the Gyanvapi Mosque on its
site. The current structure was built on an adjacent site by the Maratha ruler, Ahilya Bai Holkar of Indore in 1780.
</item 40>

<item 41>
Hellenistic period
Modern interpretations see this period as a civil war between Hellenized and orthodox forms of Judaism. Out of this revolt was formed an independent Jewish
kingdom known as the Hasmonaean Dynasty, which lasted from 165 BCE to 63 BCE. The Hasmonean Dynasty eventually disintegrated in a civil war, which coincided
with civil wars in Rome. The last Hasmonean ruler, Antigonus II Mattathias, was captured by Herod and executed in 37 BCE. In spite of originally being a revolt
against Greek overlordship, the Hasmonean kingdom and also the Herodian kingdom which followed gradually became more and more hellenized. From 37 BCE to 6 CE,
the Herodian dynasty, Jewish-Roman client kings, ruled Judea. Herod the Great considerably enlarged the Temple (see Herod's Temple), making it one of the
largest religious structures in the world. The style of the enlarged temple and other Herodian architecture shows significant Hellenistic architectural
influence.
</item 41>

<item 42>
Statue of Pope Clement X
The Statue of Pope Clement X is one of the final sculptural works executed by the Italian artist Gian Lorenzo Bernini. It depicts Pope Clement X in the act of
benediction, and is housed in the Galleria Nazionale d'Arte Antica in the Palazzo Barberini, Rome.
</item 42>

<item 43>
Vasilopita
Vasilopita (, "Vasilópita", lit. '(St.) Basil-pie' or 'king pie', see below) is a New Year's Day bread or cake in Greece and many other areas in eastern Europe
and the Balkans which contains a hidden coin or trinket which gives good luck to the receiver, like the Western European king cake. It is associated with Saint
Basil's day, January 1, in most of Greece, but in some regions, the traditions surrounding a cake with a hidden coin are attached to Epiphany or to Christmas.
It is made of a variety of dough, depending on regional and family tradition, including tsoureki. In some families, instead of dough, it is made from a custard
base called galatopita (literally milk-pita). The pie is also known as Chronópita (Χρονόπιτα  χρόνος: "chrónos ⇨ time/year" + πίτα: "píta ⇨ pie"), meaning New
Year's Pie.
</item 43>

<item 44>
Battle of Preveza
The Battle of Preveza was a naval battle that took place on 28 September 1538 near Preveza in northwestern Greece between an Ottoman fleet and that of a
Christian alliance assembled by Pope Paul III in which the Ottoman fleet defeated the allies. It occurred in the same area in the Ionian Sea as the Battle of
Actium, 31 BC. It was one of the three largest sea battles that took place in the sixteenth century Mediterranean.
</item 44>

<item 45>
Innsbruck Cathedral
Innsbruck Cathedral, also known as the Cathedral of St. James (), is an eighteenth-century Baroque cathedral of the Roman Catholic Diocese of Innsbruck in the
city of Innsbruck, Austria, dedicated to the apostle Saint James, son of Zebedee. Based on designs by the architect Johann Jakob Herkomer, the cathedral was
built between 1717 and 1724 on the site of a twelfth-century Romanesque church. The interior is enclosed by three domed vaults spanning the nave, and a dome
with lantern above the chancel. With its lavish Baroque interior, executed in part by the Asam brothers, St. James is considered among the most important
Baroque buildings in the Tyrol.
</item 45>

<item 46>
Harrison New York Temple
The Harrison New York Temple, previously known as the White Plains New York Temple, was a planned temple of The Church of Jesus Christ of Latter-day Saints (LDS
Church) that was to be constructed in Harrison, New York. Construction of the temple was to take place on a 24-acre site purchased by the LDS Church at the
intersection of Interstate 287 and Hutchinson River Parkway. Reportedly, efforts had been underway until 2004, but construction was never started and eventually
suspended. After delays by lawsuits and objections by local officials, this temple was removed from the list on the LDS Church's official temple website soon
after the dedication of the Manhattan New York Temple. Any decision to build a temple on this site would constitute a new announcement.
</item 46>

<item 47>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 47>

<item 48>
Gregorian calendar
Easter was the Sunday after the 15th day of this moon, whose 14th day was allowed to precede the equinox. Where the two systems produced different dates there
was generally a compromise so that both churches were able to celebrate on the same day. By the 10th century all churches (except some on the eastern border of
the Byzantine Empire) had adopted the Alexandrian Easter, which still placed the vernal equinox on 21 March, although Bede had already noted its drift in 725—it
had drifted even further by the 16th century.
</item 48>

<item 49>
Old St. Peter's Basilica
St. Peter's Basilica Basilica Sancti Petri 19th - century drawing of St. Peter's Basilica as it is thought to have looked around 1450. The Vatican Obelisk is on
the left, still standing on the spot where it was erected on the orders of the Emperor Caligula in 37 A.D. Basic information Geographic coordinates 41 ° 54 ′ 8
''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ / 41.90222; 12.45333 Coordinates: 41 ° 54 ′ 8 ''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ /
41.90222; 12.45333 Affiliation Roman Catholic Country Papal States Year consecrated c. 360 Ecclesiastical or organizational status Major basilica Architectural
description Architectural style Ancient Roman architecture Groundbreaking 326 - 333 (326 - 333) Completed c. 360 (c. 360)
</item 49>

<item 50>
Gothic architecture
The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the
kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal
residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous
Conciergerie, former palace of the kings of France, in Paris.
</item 50>

<item 51>
San Pietro in Ciel d'Oro
San Pietro in Ciel d'Oro (Italian for "Saint Peter in Golden Sky") is a Roman Catholic basilica (and a former cathedral) of the Augustinians in Pavia, Italy, in
the Lombardy region. Its name refers to the mosaics of gold leaf behind glass tesserae that decorates the ceiling of the apse. The plain exterior is of brick,
with sandstone quoins and window framing. The paving of the church floor is now lower than the modern street level of Piazza San Pietro in Ciel d'Oro, which
lies before its façade.
</item 51>

<item 52>
Pope John III of Alexandria
During his papacy the Muslim ruler in Damascus was Marwan I as after the death of Yazid, the son of Mu'âwiyah and his son Muawiya II, Marwan I took control of
the East and of Egypt.
</item 52>

<item 53>
Esztergom Basilica
The Primatial Basilica of the Blessed Virgin Mary Assumed Into Heaven and St Adalbert (), also known as the Esztergom Basilica (), is an ecclesiastic basilica
in Esztergom, Hungary, the mother church of the Archdiocese of Esztergom-Budapest, and the seat of the Catholic Church in Hungary. It is dedicated to the Saint
Mary of the Assumption and Saint Adalbert.
</item 53>

<item 54>
Icaria Planum
Icaria Planum is a region on Mars in the Thaumasia quadrangle of Mars that is 566.59 km across and is located at 43.27 S and
</item 54>

<item 55>
Vibullia Alcia Agrippina
Herodes Atticus with his wife, the Roman Aristocrat Aspasia Annia Regilla, had erected a great outdoor nymphaeum (a monumental fountain) at Olympia, Greece. The
monumental fountain features statues and honors members of the ruling imperial family, relatives of Herodes Atticus and his wife. Among the statues is a statue
of Vibullia. The statue bust of Vibullia is on display at the Archaeological Museum of Olympia.
</item 55>

<item 56>
Armenians
The first Armenian churches were built between the 4th and 7th century, beginning when Armenia converted to Christianity, and ending with the Arab invasion of
Armenia. The early churches were mostly simple basilicas, but some with side apses. By the fifth century the typical cupola cone in the center had become widely
used. By the seventh century, centrally planned churches had been built and a more complicated niched buttress and radiating Hrip'simé style had formed. By the
time of the Arab invasion, most of what we now know as classical Armenian architecture had formed.
</item 56>

<item 57>
Adhai Din Ka Jhonpra
The original building was partially destroyed and converted into a mosque by Qutb - ud - Din - Aibak of Delhi in the late 12th century. According to a local
legend, after defeating Vigraharaja's nephew Prithviraja III in the Second Battle of Tarain, Muhammad Ghori passed through Ajmer. There, he saw the magnificent
temples, and ordered his slave general Qutb - ud - Din - Aibak to destroy them, and construct a mosque -- all within 60 hours (that is, ​ 2 ⁄ days). The
artisans could not build a complete mosque in 60 hours time, but constructed a brick screen wall where Ghori could offer prayers. By the end of the century, a
complete mosque was built.
</item 57>

<item 58>
The Worship of Venus
The Worship of Venus is an oil on canvas painting by the Italian artist Titian completed between 1518–1519, housed at the Museo del Prado in Madrid, Spain. It
describes a Roman rite of worship conducted in honour of the goddess Venus each 1 April. On this occasion, women would make offerings to representations of the
goddess so as to cleanse "every blemish on their bodies".
</item 58>

<item 59>
Monastery of Aguas Vivas
The Monastery of Santa María de Aguas Vivas, located in the municipality of Carcaixent (Valencia), Spain, is a religious building dating back to the 13th
century.
</item 59>

<item 60>
Hellenistic period
The worship of dynastic ruler cults was also a feature of this period, most notably in Egypt, where the Ptolemies adopted earlier Pharaonic practice, and
established themselves as god-kings. These cults were usually associated with a specific temple in honor of the ruler such as the Ptolemaieia at Alexandria and
had their own festivals and theatrical performances. The setting up of ruler cults was more based on the systematized honors offered to the kings (sacrifice,
proskynesis, statues, altars, hymns) which put them on par with the gods (isotheism) than on actual belief of their divine nature. According to Peter Green,
these cults did not produce genuine belief of the divinity of rulers among the Greeks and Macedonians. The worship of Alexander was also popular, as in the long
lived cult at Erythrae and of course, at Alexandria, where his tomb was located.
</item 60>

<item 61>
Mosaic
Some of the best examples of later Islamic mosaics were produced in Moorish Spain. The golden mosaics in the mihrab and the central dome of the Great Mosque in
Corduba have a decidedly Byzantine character. They were made between 965 and 970 by local craftsmen, supervised by a master mosaicist from Constantinople, who
was sent by the Byzantine Emperor to the Umayyad Caliph of Spain. The decoration is composed of colorful floral arabesques and wide bands of Arab calligraphy.
The mosaics were purported to evoke the glamour of the Great Mosque in Damascus, which was lost for the Umayyad family.
</item 61>

<item 62>
Alexandria Bucephalous
Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the
Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus
had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards,
suggesting it was intended as a center of commerce.
</item 62>

<item 63>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 63>

<item 64>
Basilica del Santo Niño
The Basílica Minore del Santo Niño de Cebú (Minor Basilica of the Holy Child of Cebú) commonly known as the Santo Niño Basilica, is a minor basilica in Cebu
City in the Philippines that was founded in the 1565 by Fray Andrés de Urdaneta, O.S.A. and Fray Diego de Herrera, O.S.A.. The oldest Roman Catholic church in
the country, it is built on the spot where the image of the Santo Niño de Cebú was found during the expedition of Miguel López de Legazpi. The icon, a statuette
of the Child Jesus, is the same one presented by Ferdinand Magellan to the chief consort of Rajah Humabon upon the royal couple's christening on April 14, 1521.
It was found by a soldier named Juan de Camuz forty years later, preserved in a wooden box, after Legazpi had razed a local village. When Pope Paul VI made the
church a basilica in 1965, he declared it to be "the symbol of the birth and growth of Christianity in the Philippines."
</item 64>

<item 65>
Kathmandu
The Pashupatinath Temple is a famous 5th century Hindu temple dedicated to Lord Shiva (Pashupati). Located on the banks of the Bagmati River in the eastern part
of Kathmandu, Pashupatinath Temple is the oldest Hindu temple in Kathmandu. It served as the seat of national deity, Lord Pashupatinath, until Nepal was
secularized. However, a significant part of the temple was destroyed by Mughal invaders in the 14th century and little or nothing remains of the original
5th-century temple exterior. The temple as it stands today was built in the 19th century, although the image of the bull and the black four-headed image of
Pashupati are at least 300 years old. The temple is a UNESCO World Heritage Site. Shivaratri, or the night of Lord Shiva, is the most important festival that
takes place here, attracting thousands of devotees and sadhus.[citation needed]
</item 65>

<item 66>
Twelve Days of Christmas
Twelve Days of Christmas The Adoration of the Magi. Fresco in the Lower Church of the Basilica of San Francesco d'Assisi in Assisi, Italy Observed by Christians
Type Christian Observances Varies by denomination, culture, and nation Date 25 December -- 5 January, inclusive Frequency annual Related to Christmas Day,
Christmastide, Twelfth Night, Epiphany, and Epiphanytide
</item 66>

<item 67>
Erfurt Cathedral
Erfurt Cathedral (, officially "Hohe Domkirche St. Marien zu Erfurt", English: Cathedral Church of St Mary at Erfurt), also known as St Mary's Cathedral, is the
largest and oldest church building in the Thuringian city of Erfurt, central Germany. It is the episcopal seat of the Roman Catholic Diocese of Erfurt. The
cathedral was mainly built in the International Gothic style and is located on a hillside overlooking the main town square (, Cathedral Square). Former German
names include and .
</item 67>

<item 68>
Mary, mother of Jesus
Ephesus is a cultic centre of Mary, the site of the first Church dedicated to her and the rumoured place of her death. Ephesus was previously a centre for
worship of Artemis a virgin goddess. The Temple of Artemis at Ephesus being regarded as one of the Seven Wonders of the Ancient World The cult of Mary was
furthered by Queen Theodora in the 6th Century. According to William E. Phipps, in the book Survivals of Roman Religion "Gordon Laing argues convincingly that
the worship of Artemis as both virgin and mother at the grand Ephesian temple contributed to the veneration of Mary."
</item 68>

<item 69>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 69>

<item 70>
Monastery of the Virgins
The Monastery of the Virgins is a structure uncovered during Benjamin Mazar's excavations south of Jerusalem's Temple Mount. The large number of Christian
religious finds from the site have prompted its identification with a monastery described by a pilgrim, Theodosius the archdeacon, in his "De Situ Terrae
Sanctae", a work of the early 6th century. The building was constructed in the 4th century on the remains of an earlier Herodian building identified with the
Second Temple courthouse, and was destroyed during the Persian sack of Jerusalem in 614.
</item 70>

<item 71>
State church of the Roman Empire
Nicene Christianity became the state church of the Roman Empire with the Edict of Thessalonica in 380 AD, when Emperor Theodosius I made it the Empire's sole
authorized religion. The Eastern Orthodox Church, Oriental Orthodoxy, and the Catholic Church each claim to be the historical continuation of this church in its
original form, but do not identify with it in the caesaropapist form that it took later. Unlike Constantine I, who with the Edict of Milan of 313 AD had
established tolerance for Christianity without placing it above other religions and whose involvement in matters of the Christian faith extended to convoking
councils of bishops who were to determine doctrine and to presiding at their meetings, but not to determining doctrine himself, Theodosius established a single
Christian doctrine (specified as that professed by Pope Damasus I of Rome and Pope Peter II of Alexandria) as the Empire's official religion.
</item 71>

<item 72>
Immaculate Conception
Contemporary Eastern Orthodox Christians often object to the dogmatic declaration of her immaculate conception as an "over-elaboration" of the faith and because
they see it as too closely connected with a particular interpretation of the doctrine of ancestral sin. All the same, the historical and authentic tradition of
Mariology in Byzantium took its historical point of departure from Sophronios, Damascene, and their imitators. The most famous Eastern Orthodox theologian to
imply Mary's Immaculate Conception was St. Gregory Palamas. Though many passages from his works were long known to extol and attribute to Mary a Christlike
holiness in her human nature, traditional objections to Palamas' disposition toward the Immaculate Conception typically rely on a poor understanding of his
doctrine of "the purification of Mary" at the Annunciation. Not only did he explicitly cite St.
</item 72>

<item 73>
Mantua Cathedral
Mantua Cathedral () in Mantua, Lombardy, northern Italy, is a Roman Catholic cathedral dedicated to Saint Peter. It is the seat of the Bishop of Mantua.
</item 73>

<item 74>
Siege of Jerusalem (636–637)
In 634, Abu Bakr died and was succeeded by Umar, who continued his own war of conquest. In May 636, Emperor Heraclius launched a major expedition to regain the
lost territory, but his army was defeated decisively at the Battle of Yarmouk in August 636. Thereafter, Abu Ubaidah, the Muslim commander - in - chief of the
Rashidun army in Syria, held a council of war in early October 636 to discuss future plans. Opinions of objectives varied between the coastal city of Caesarea
and Jerusalem. Abu Ubaidah could see the importance of both these cities, which had resisted all Muslim attempts at capture. Unable to decide on the matter, he
wrote to Caliph Umar for instructions. In his reply, the caliph ordered them to capture the latter. Accordingly, Abu Ubaidah marched towards Jerusalem from
Jabiya, with Khalid ibn Walid and his mobile guard leading the advance. The Muslims arrived at Jerusalem around early November, and the Byzantine garrison
withdrew into the fortified city.
</item 74>

<item 75>
Paris
Montmartre gained its name from the martyrdom of Saint Denis, first bishop of Paris, atop the Mons Martyrum, "Martyr's mound", in 250.
</item 75>

<item 76>
Đakovo Cathedral
Đakovo Cathedral is the biggest sacral newly built building of Croatian historicism. The St. Peter Cathedral in Đakovo is the town's most famous landmark and
the most important sacral object.
</item 76>

<item 77>
Mosaic
Later fresco replaced the more labor-intensive technique of mosaic in Western-Europe, although mosaics were sometimes used as decoration on medieval cathedrals.
The Royal Basilica of the Hungarian kings in Székesfehérvár (Alba Regia) had a mosaic decoration in the apse. It was probably a work of Venetian or Ravennese
craftsmen, executed in the first decades of the 11th century. The mosaic was almost totally destroyed together with the basilica in the 17th century. The Golden
Gate of the St. Vitus Cathedral in Prague got its name from the golden 14th-century mosaic of the Last Judgement above the portal. It was executed by Venetian
craftsmen.
</item 77>

<item 78>
Al-Aqsa Mosque
Islamic tradition holds that Muhammad led prayers towards this site until the seventeenth month after the emigration, when God directed him to turn towards the
Kaaba.
</item 78>

<item 79>
San Pietro, Modena
The Monastery and Church of San Pietro (St Peter) is a building complex located on Via San Pietro in central Modena, Italy. The site still hosts an active
Benedictine monastery, and the temple now serves as a parish church.
</item 79>

<item 80>
Religion in ancient Rome
Livy presents these as signs of widespread failure in Roman religio. The major prodigies included the spontaneous combustion of weapons, the apparent shrinking
of the sun's disc, two moons in a daylit sky, a cosmic battle between sun and moon, a rain of red-hot stones, a bloody sweat on statues, and blood in fountains
and on ears of corn: all were expiated by sacrifice of "greater victims". The minor prodigies were less warlike but equally unnatural; sheep become goats, a hen
become a cock (and vice versa) – these were expiated with "lesser victims". The discovery of an androgynous four-year-old child was expiated by its drowning and
the holy procession of 27 virgins to the temple of Juno Regina, singing a hymn to avert disaster: a lightning strike during the hymn rehearsals required further
expiation. Religious restitution is proved only by Rome's victory.
</item 80>

<item 81>
The Vision of Constantine (Bernini)
The Vision of Constantine is an equestrian sculpture by the Italian artist Gian Lorenzo Bernini, located in the Scala Regia by St. Peter's Basilica in Vatican
City. Originally commissioned as a free standing work of art within St. Peter's itself, the sculpture was finally unveiled in 1670 as an integral part of the
Scala Regia - Bernini's redesigned stairway between St. Peter's Basilica and the Vatican Palace. Unlike other large works by Bernini, art historians have
suggested that this work was almost entirely undertaken by him - no other sculptors have been recorded as receiving payment. Bernini's overall fee was 7,000
Roman scudi.
</item 81>

<item 82>
Crucifixion of Jesus
An early non-Christian reference to the crucifixion of Jesus is likely to be Mara Bar-Serapion's letter to his son, written sometime after AD 73 but before the
3rd century AD. The letter includes no Christian themes and the author is presumed to be a pagan. The letter refers to the retributions that followed the unjust
treatment of three wise men: Socrates, Pythagoras, and "the wise king" of the Jews. Some scholars see little doubt that the reference to the execution of the
"king of the Jews" is about the crucifixion of Jesus, while others place less value in the letter, given the possible ambiguity in the reference.
</item 82>

<item 83>
Hellenistic period
Between 301 and 219 BCE the Ptolemies ruled Judea in relative peace, and Jews often found themselves working in the Ptolemaic administration and army, which led
to the rise of a Hellenized Jewish elite class (e.g. the Tobiads). The wars of Antiochus III brought the region into the Seleucid empire; Jerusalem fell to his
control in 198 and the Temple was repaired and provided with money and tribute. Antiochus IV Epiphanes sacked Jerusalem and looted the Temple in 169 BCE after
disturbances in Judea during his abortive invasion of Egypt. Antiochus then banned key Jewish religious rites and traditions in Judea. He may have been
attempting to Hellenize the region and unify his empire and the Jewish resistance to this eventually led to an escalation of violence. Whatever the case,
tensions between pro and anti-Seleucid Jewish factions led to the 174–135 BCE Maccabean Revolt of Judas Maccabeus (whose victory is celebrated in the Jewish
festival of Hanukkah).
</item 83>

<item 84>
Alatri Cathedral
Alatri Cathedral, otherwise the Basilica of Saint Paul (; "Basilica concattedrale di San Paolo apostolo"), is a Roman Catholic cathedral in Alatri, Lazio,
Italy, dedicated to Saint Paul. It was formerly the cathedral of the Diocese of Alatri. Since 30 September 1986 it has been a co-cathedral of the Diocese of
Anagni-Alatri. Pope Pius XII declared it a basilica minor on 10 September 1950.
</item 84>

<item 85>
Casa Verona's Mosque
Casa Verona's Mosque is a mosque in the Muthialpet area of Georgetown in Chennai, India. It is one of the oldest mosques in the city and was constructed by Casa
Verona, a "dubash" of the British East India Company.
</item 85>

<item 86>
Vatican City
The name Vatican city was first used in the Lateran Treaty, signed on 11 February 1929, which established the modern city - state. The name is taken from
Vatican Hill, the geographic location of the state. ``Vatican ''is derived from the name of an Etruscan settlement, Vatica or Vaticum meaning garden, located in
the general area the Romans called vaticanus ager,`` Vatican territory''.
</item 86>

<item 87>
History of the Rosary
Several Roman Catholic Marian churches around the world have also been named after the rosary, e.g. Our Lady of the Rosary Basilica, in Rosario Argentina, the
Rosary Basilica in Lourdes and Nossa Senhora do Rosário in Porto Alegre, Brazil.
</item 87>

<item 88>
Middle Ages
The ecclesiastical structure of the Roman Empire survived the movements and invasions in the west mostly intact, but the papacy was little regarded, and few of
the western bishops looked to the bishop of Rome for religious or political leadership. Many of the popes prior to 750 were more concerned with Byzantine
affairs and eastern theological controversies. The register, or archived copies of the letters, of Pope Gregory the Great (pope 590–604) survived, and of those
more than 850 letters, the vast majority were concerned with affairs in Italy or Constantinople. The only part of Western Europe where the papacy had influence
was Britain, where Gregory had sent the Gregorian mission in 597 to convert the Anglo-Saxons to Christianity. Irish missionaries were most active in Western
Europe between the 5th and the 7th centuries, going first to England and Scotland and then on to the continent. Under such monks as Columba (d. 597) and
Columbanus (d. 615), they founded monasteries, taught in Latin and Greek, and authored secular and religious works.
</item 88>

<item 89>
St. Peter's Basilica
The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti
Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
</item 89>

<item 90>
Cyprus
The Ottomans abolished the feudal system previously in place and applied the millet system to Cyprus, under which non-Muslim peoples were governed by their own
religious authorities. In a reversal from the days of Latin rule, the head of the Church of Cyprus was invested as leader of the Greek Cypriot population and
acted as mediator between Christian Greek Cypriots and the Ottoman authorities. This status ensured that the Church of Cyprus was in a position to end the
constant encroachments of the Roman Catholic Church. Ottoman rule of Cyprus was at times indifferent, at times oppressive, depending on the temperaments of the
sultans and local officials, and the island began over 250 years of economic decline.
</item 90>

<item 91>
Eutaw Place Temple
Eutaw Place Temple is a large, eclectically-styled former synagogue on Eutaw Place in the Bolton Hill neighborhood of Baltimore, Maryland. The temple was
constructed to serve the German Jewish immigrant community. Originally built as a synagogue for the Temple Oheb Shalom congregation, the property was sold to
the Prince Hall Masons in 1960. It was built in 1892 as the second home of the Oheb Shalom congregation, and borrows design elements from the Great Synagogue of
Florence. The architect was Joseph Evans Sperry of Baltimore.
</item 91>

<item 92>
African Meeting House
The façade of the African Meeting House is an adaptation of a design for a townhouse published by Boston architect Asher Benjamin. In addition to its religious
and educational activities, the meeting house became a place for celebrations and political and anti-slavery meetings. The African Meeting House was remodeled
by the congregation in the 1850s.
</item 92>

<item 93>
Egypt
Although Egypt was a majority Christian country before the 7th Century, after Islam arrived, the country was slowly Islamified to become a majority Muslim
country. Egypt emerged as a centre of politics and culture in the Muslim world. Under Anwar Sadat, Islam became the official state religion and Sharia the main
source of law. It is estimated that 15 million Egyptians follow Native Sufi orders, with the Sufi leadership asserting that the numbers are much greater as many
Egyptian Sufis are not officially registered with a Sufi order.
</item 93>

<item 94>
Mary, mother of Jesus
In the 19th century, a house near Ephesus in Turkey was found, based on the visions of Anne Catherine Emmerich, an Augustinian nun in Germany. It has since been
visited as the House of the Virgin Mary by Roman Catholic pilgrims who consider it the place where Mary lived until her assumption. The Gospel of John states
that Mary went to live with the Disciple whom Jesus loved,[Jn 19:27] identified as John the Evangelist.[citation needed] Irenaeus and Eusebius of Caesarea wrote
in their histories that John later went to Ephesus, which may provide the basis for the early belief that Mary also lived in Ephesus with John.
</item 94>

<item 95>
Gethsemane
Gethsemane (Greek: Γεθσημανή, Gethsemane; Hebrew: גת שמנים ‎, Gat Shmanim; Classical Syriac: ܓܕܣܡܢ ‎, Gaḏ Šmānê, lit. ``oil press '') is an urban garden at the
foot of the Mount of Olives in Jerusalem, most famous as the place where Jesus prayed and his disciples slept the night before his crucifixion; i.e. the site
recorded as where the agony in the garden took place.
</item 95>

<item 96>
Cathedral Basilica of Lima
The Basilica Cathedral of Lima, otherwise Lima Cathedral, is a Roman Catholic cathedral located in the Plaza Mayor of downtown Lima, Peru.  Construction began
in 1535, and the building has undergone many reconstructions and transformations since. It retains its colonial structure and facade. It is dedicated to St
John, Apostle and Evangelist.
</item 96>

<item 97>
Barnabas
Although the date, place, and circumstances of his death are historically unverifiable, Christian tradition holds that Barnabas was martyred at Salamis, Cyprus,
in 61 AD. He is traditionally identified as the founder of the Cypriot Orthodox Church. The feast day of Barnabas is celebrated on June 11.
</item 97>

<item 98>
Sant'Eustachio
Sant'Eustachio is a Roman Catholic titular church and minor basilica in Rome, named for the martyr Saint Eustace. It is located on Via di Sant'Eustachio in the
rione Sant'Eustachio, a block west of the Pantheon and via della Rotonda, and a block east of Sant'Ivo alla Sapienza and the Via della Dogana Vecchia.
</item 98>

<item 99>
Crucifixion of Jesus
The consensus of modern scholarship is that the New Testament accounts represent a crucifixion occurring on a Friday, but a Thursday or Wednesday crucifixion
have also been proposed. Some scholars explain a Thursday crucifixion based on a "double sabbath" caused by an extra Passover sabbath falling on Thursday dusk
to Friday afternoon, ahead of the normal weekly Sabbath. Some have argued that Jesus was crucified on Wednesday, not Friday, on the grounds of the mention of
"three days and three nights" in Matthew before his resurrection, celebrated on Sunday. Others have countered by saying that this ignores the Jewish idiom by
which a "day and night" may refer to any part of a 24-hour period, that the expression in Matthew is idiomatic, not a statement that Jesus was 72 hours in the
tomb, and that the many references to a resurrection on the third day do not require three literal nights.
</item 99>

<item 100>
Ieud Hill Church
The Ieud Hill Church (), dedicated to the Nativity of the Virgin, is a Romanian Orthodox church in Ieud Commune, Maramureș County, Romania. Built in the early
17th century, it is one of eight buildings that make up the wooden churches of Maramureș UNESCO World Heritage Site, and is also listed as a historic monument
by the country's Ministry of Culture and Religious Affairs. Its name comes from the fact that it is located on a hill, and is used to distinguish it from the
Ieud Valley Church.
</item 100>
=== END ITEM id=d690796e2f3c6155 ===
