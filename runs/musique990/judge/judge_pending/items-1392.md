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

=== ITEM id=c3648cd8f737a357 ===
Gold sentences and facts:
Sentence 0: Auctor is Latin for author or originator. The term is used in Scholasticism for a "renowned scholar", and in biological taxonomy for the scientist describing a species or other taxon. The term is widely replaced by author in English-language works.
  Fact 0.0: Auctor is Latin for author or originator.
  Fact 0.1: The term 'auctor' is used in Scholasticism for a 'renowned scholar'.
  Fact 0.2: The term 'auctor' is used in biological taxonomy for the scientist describing a species or other taxon.
  Fact 0.3: The term 'auctor' is widely replaced by 'author' in English-language works.
Sentence 1: Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to Hildegard.
  Fact 1.0: Rotrude was also referred to as Hruodrud or Hruodhaid.
  Fact 1.1: Rotrude was born in 775 or 778.
  Fact 1.2: Rotrude died on 6 June 810.
  Fact 1.3: Rotrude was a Frankish princess.
  Fact 1.4: Rotrude was the second daughter of Charlemagne.
  Fact 1.5: Rotrude's mother was Hildegard, whom Charlemagne married.
Sentence 2: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 2.0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the 'Carolingian Renaissance'.
  Fact 2.1: Literacy increased during the Carolingian Renaissance.
  Fact 2.2: Development in the arts, architecture and jurisprudence increased during the Carolingian Renaissance.
  Fact 2.3: Liturgical and scriptural studies increased during the Carolingian Renaissance.
  Fact 2.4: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 2.5: Alcuin brought the education available in the monasteries of Northumbria.
  Fact 2.6: Charlemagne's chancery, or writing office, made use of a new script known today as Carolingian minuscule.
  Fact 2.7: Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 2.8: Charlemagne sponsored changes in church liturgy.
  Fact 2.9: Charlemagne imposed the Roman form of church service on his domains.
  Fact 2.10: Charlemagne sponsored the use of Gregorian chant in liturgical music for the churches.
  Fact 2.11: An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics.
  Fact 2.12: This copying, correcting, and dissemination aimed at encouraging learning.
  Fact 2.13: New works on religious topics and schoolbooks were also produced.
  Fact 2.14: Grammarians of the period modified the Latin language.
  Fact 2.15: Grammarians changed Latin from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government.
  Fact 2.16: By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.

Retrieved items:
<item 1>
Herodes Atticus
Herodes Atticus (, "Hērōidēs ho Attikos"; 177), or Atticus Herodes, was a distinguished and rich Greek aristocrat and sophist who served as a Roman senator.
Appointed consul at Rome in 143, he was the first Greek to hold the rank of "consul ordinarius", as opposed to "consul suffectus". In Latin, his full name was
given as Lucius Vibullius Hipparchus Tiberius Claudius Atticus Herodes (). According to Philostratus, Herodes Atticus was a notable proponent of the Second
Sophistic. M.I. Finley described Herodes Atticus as "patron of the arts and letters (and himself a writer and scholar of importance), public benefactor on an
imperial scale, not only in Athens but elsewhere in Greece and Asia Minor, holder of many important posts, friend and kinsman of emperors."
</item 1>

<item 2>
Humanism
After 1517, when the new invention of printing made these texts widely available, the Dutch humanist Erasmus, who had studied Greek at the Venetian printing
house of Aldus Manutius, began a philological analysis of the Gospels in the spirit of Valla, comparing the Greek originals with their Latin translations with a
view to correcting errors and discrepancies in the latter. Erasmus, along with the French humanist Jacques Lefèvre d'Étaples, began issuing new translations,
laying the groundwork for the Protestant Reformation. Henceforth Renaissance humanism, particularly in the German North, became concerned with religion, while
Italian and French humanism concentrated increasingly on scholarship and philology addressed to a narrow audience of specialists, studiously avoiding topics
that might offend despotic rulers or which might be seen as corrosive of faith. After the Reformation, critical examination of the Bible did not resume until
the advent of the so-called Higher criticism of the 19th-century German Tübingen school.
</item 2>

<item 3>
House of Luxembourg
The House of Luxembourg (; ) was a late medieval European royal family, whose members between 1308 and 1437 ruled as King of the Romans and Holy Roman Emperors
as well as Kings of Bohemia ("Čeští králové, König von Böhmen") and Hungary. Their rule over the Holy Roman Empire was twice interrupted by the rival House of
Wittelsbach.
</item 3>

<item 4>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 4>

<item 5>
Old English
A later literary standard, dating from the later 10th century, arose under the influence of Bishop Æthelwold of Winchester, and was followed by such writers as
the prolific Ælfric of Eynsham ("the Grammarian"). This form of the language is known as the "Winchester standard", or more commonly as Late West Saxon. It is
considered to represent the "classical" form of Old English. It retained its position of prestige until the time of the Norman Conquest, after which English
ceased for a time to be of importance as a literary language.
</item 5>

<item 6>
Thomas Roe
In 1614, Roe was elected Member of Parliament for Tamworth. From 1615 to 1618, he was ambassador to the court at Agra, India, of the Great Mughal Ruler,
Jahangir. The principal object of the mission was to obtain protection for the East India Company `s factory at Surat. At the Mughal court, Roe allegedly became
a favorite of Jahangir and may have been his drinking partner. This greatly enhanced Roe's status with the Mughals. His journal was a valuable source of
information for the reign of Jahangir.
</item 6>

<item 7>
Dutch language
Until roughly the 16th century, speakers of all the varieties of the West Germanic languages from the mouth of the Rhine to the Alps had been accustomed to
refer to their native speech as Dietsch, (Neder)duyts or some other cognate of theudisk. This let inevitably to confusion since similar terms referred to
different languages. Therefore, in the 16th century, a differentiation took place. Owing to Dutch commercial and colonial rivalry in the 16th and 17th
centuries, the English term came to refer exclusively to the Dutch. A notable exception is Pennsylvania Dutch, which is a West Central German variety called
Deitsch by its speakers. Jersey Dutch, on the other hand, as spoken until the 1950s in New Jersey, is a Dutch-based creole.
</item 7>

<item 8>
Aragorn
2931 Death 1 March, F.A. 120 (age 210) Once Owned Andúril Ring of Barahir Sceptre of Annúminas Notable Aliases Elessar (Elfstone) Telcontar (``Strider '')
Thorongil (`` Eagle of the Star'') Estel (``Hope '') Family Spouse (s) Arwen Parentage Arathorn II and Gilraen; Elrond (foster father) Children Eldarion, at
least two daughters Other Notable Relations Isildur Anárion Elendil Elros Book Appearances The Fellowship of the Ring The Two Towers The Return of the King
Portrayed By Viggo Mortensen Major character in The Fellowship of the Ring The Two Towers The Return of the King Portrayals in adaptations The Lord of the
Rings: The Fellowship of the Ring (film) The Lord of the Rings: The Two Towers (film) The Lord of the Rings: The Return of the King (film)
</item 8>

<item 9>
Andries de Graeff
Free Imperial Knight Andries de Graeff (19 February 1611 – 30 November 1678) was a very powerful member of the Amsterdam branch of the De Graeff - family during
the Dutch Golden Age. He became a mayor of Amsterdam and a powerful Amsterdam regent after the death of his older brother Cornelis de Graeff. Like him and their
father Jacob Dircksz de Graeff he opposed the house of Orange. In the mid-17th century he controlled the finances and politics.
</item 9>

<item 10>
Antonia the Elder
Antonia Major also known as Julia Antonia Major (Latin: Antonia Maior, "PIR" A 884) (born August/September 39 BC), also known as Antonia the Elder, was a
daughter of Triumvir Mark Antony and Octavia the Younger and a relative of the first Roman emperors of the Julio-Claudian dynasty. She was a niece of the first
emperor Augustus, step cousin of the emperor Tiberius, paternal great-aunt of the emperor Caligula, maternal aunt and great-aunt-in law of the emperor Claudius,
and paternal grandmother and maternal great-great aunt of the emperor Nero.
</item 10>

<item 11>
Trotta (film)
Trotta is a 1971 West German film directed by Johannes Schaaf. It is based on the 1938 novel "Die Kapuzinergruft" ("The Emperor's Tomb") by Austrian author
Joseph Roth. It was chosen as West Germany's official submission to the 45th Academy Awards for Best Foreign Language Film, but did not manage to receive a
nomination. It was also entered into the 1972 Cannes Film Festival.
</item 11>

<item 12>
Reginald Pole
Reginald Pole (12 March 1500 -- 17 November 1558) was an English cardinal of the Roman Catholic Church and the last Roman Catholic Archbishop of Canterbury,
holding the office from 1556 to 1558, during the Counter Reformation.
</item 12>

<item 13>
Apronia
Saint Apronia () was a nun and saint of the sixth century. She was born near Trier, and was the sister of Bishop Aprus of Toul, from whom she received the veil.
She is recorded as having died at a convent in Troyes. Her feast day is July 15.
</item 13>

<item 14>
Normans
The Norman dynasty had a major political, cultural and military impact on medieval Europe and even the Near East. The Normans were famed for their martial
spirit and eventually for their Christian piety, becoming exponents of the Catholic orthodoxy into which they assimilated. They adopted the Gallo-Romance
language of the Frankish land they settled, their dialect becoming known as Norman, Normaund or Norman French, an important literary language. The Duchy of
Normandy, which they formed by treaty with the French crown, was a great fief of medieval France, and under Richard I of Normandy was forged into a cohesive and
formidable principality in feudal tenure. The Normans are noted both for their culture, such as their unique Romanesque architecture and musical traditions, and
for their significant military accomplishments and innovations. Norman adventurers founded the Kingdom of Sicily under Roger II after conquering southern Italy
on the Saracens and Byzantines, and an expedition on behalf of their duke, William the Conqueror, led to the Norman conquest of England at the Battle of
Hastings in 1066.
</item 14>

<item 15>
Julia the Younger
Her younger sister Agrippina the Elder and youngest full brother, Marcus Vipsanius Agrippa Postumus, were named after their natural father only until Agrippa
Postumus was adopted by Augustus as "Marcus Julius Caesar Agrippa Postumus". Likewise, her eldest half-sisters, Vipsania Agrippina and Vipsania Marcella, were
named after their father. Her younger half-brother, unnamed in contemporary sources, was later sometimes dubbed "Tiberillus," after his father Tiberius, and
died young.
</item 15>

<item 16>
Roman Republic
The Hortensian Law deprived the patricians of their last weapon against the plebeians, and thus resolved the last great political question of the era. No such
important political changes occurred between 287 BC and 133 BC. The important laws of this era were still enacted by the senate. In effect, the plebeians were
satisfied with the possession of power, but did not care to use it. The senate was supreme during this era because the era was dominated by questions of foreign
and military policy. This was the most militarily active era of the Roman Republic.
</item 16>

<item 17>
History of Rome
After 650 BC, the Etruscans became dominant in Italy and expanded into north - central Italy. Roman tradition claimed that Rome had been under the control of
seven kings from 753 to 509 BC beginning with the mythical Romulus who was said to have founded the city of Rome along with his brother Remus. The last three
kings were said to be Etruscan (at least partially) -- namely Tarquinius Priscus, Servius Tullius and Tarquinius Superbus. (Priscus is said by the ancient
literary sources to be the son of a Greek refugee and an Etruscan mother.) Their names refer to the Etruscan town of Tarquinia.
</item 17>

<item 18>
Romance of the Underworld
Romance of the Underworld is a 1928 American silent film drama produced and distributed by Fox Film Corporation. Directed by Irving Cummings and starring Mary
Astor. It is taken from a stage play called "A Romance of the Underworld" by Paul Armstrong. A previous version of the story was filmed as "A Romance of the
Underworld" in 1918 by director James Kirkwood with Catherine Calvert in Astor's part. The 1928 film is extant at the Museum of Modern Art. And also in a
European archive.
</item 18>

<item 19>
King Arthur
The historical basis for the King Arthur legend has long been debated by scholars. One school of thought, citing entries in the Historia Brittonum (History of
the Britons) and Annales Cambriae (Welsh Annals), sees Arthur as a genuine historical figure, a Romano - British leader who fought against the invading Anglo -
Saxons some time in the late 5th to early 6th century. The Historia Brittonum, a 9th - century Latin historical compilation attributed in some late manuscripts
to a Welsh cleric called Nennius, contains the first datable mention of King Arthur, listing twelve battles that Arthur fought. These culminate in the Battle of
Badon, where he is said to have single - handedly killed 960 men. Recent studies, however, question the reliability of the Historia Brittonum.
</item 19>

<item 20>
Thuringia
Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814, and the territory was included within the Napoleonic
Confederation of the Rhine organized in 1806. The 1815 Congress of Vienna confirmed these changes and the Thuringian states' inclusion in the German
Confederation; the Kingdom of Prussia also acquired some Thuringian territory and administered it within the Province of Saxony. The Thuringian duchies which
became part of the German Empire in 1871 during the Prussian-led unification of Germany were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg,
Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, Schwarzburg-Rudolstadt and the two principalities of Reuss Elder Line and Reuss Younger Line. In 1920, after World
War I, these small states merged into one state, called Thuringia; only Saxe-Coburg voted to join Bavaria instead. Weimar became the new capital of Thuringia.
The coat of arms of this new state was simpler than they had been previously.
</item 20>

<item 21>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 21>

<item 22>
Mildburh
Mildburh was a daughter of Merewalh, King of the Mercian sub-kingdom of Magonsaete, and Domne Eafe. She was the older sister of Saint Mildrith and Saint
Mildgytha. The three sisters have been likened to the three theological virtues: Milburh to faith, Mildgytha to hope, and Mildrith to charity.
</item 22>

<item 23>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 23>

<item 24>
Middle Ages
By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
</item 24>

<item 25>
Julia Livilla
Julia Livilla was the youngest great-granddaughter of Emperor Augustus, great-niece and adoptive granddaughter of the Emperor Tiberius, sister of the Emperor
Caligula, niece of the Emperor Claudius, and through her eldest sister Agrippina the Younger, maternal aunt of the Emperor Nero. In most ancient literary
sources, on inscriptions and on coins, she is simply called "Julia". It is possible that she dropped the use of her cognomen after the "damnatio memoriae" of
her paternal aunt Livilla (sister of Germanicus and Claudius) after whom she was named. However, on her sepulchral inscription, she is explicitly named
"Livilla, daughter of Germanicus", which suggests that in her time she was called either "Julia" or "Livilla".
</item 25>

<item 26>
List of state leaders in 1616
Kingdom of Denmark -- Christian IV (1588 -- 1648) Duchy of Schleswig -- Christian IV (1588 -- 1648) and John Adolphus (1590 -- 1616) in condominial rule
Christian IV (1588 -- 1648) and Frederick III (1616 -- 1659) in condominial rule England - James I, King of England (1603 -- 1625) France - Louis XIII, King of
France (1610 -- 1643) Holy Roman Empire -- Matthias, Holy Roman Emperor (1612 -- 1619) Bremen, Prince - Archbishopric -- John Frederick, Lutheran Administrator
of the Prince - Archbishopric (1596 -- 1634) Holstein, Duchy -- Christian IV (1588 -- 1648) and John Adolphus (1590 -- 1616) in condominial rule Christian IV
(1588 -- 1648) and Frederick III (1616 -- 1659) in condominial rule Prince - Bishopric of Lübeck -- John Frederick,
</item 26>

<item 27>
Middle Ages
Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did
development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen
and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as
Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy,
imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for
scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning.
New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of
the Roman Empire into a more flexible form to fit the needs of the church and government.
</item 27>

<item 28>
Toul
In 612, King Theudebert II of Austrasia was defeated by King Theuderic II of Burgundy near Toul. By the Treaty of Meerssen of 870, Toul became part of East
Francia, the later Holy Roman Empire. During the High Middle Ages, it became a Free Imperial City. Toul was annexed to France by King Henry II in 1552; this was
recognized by the Holy Roman Empire in the Peace of Westphalia of 1648. It then was a part of the French province of the Three Bishoprics.
</item 28>

<item 29>
Friedrich Christian, Margrave of Meissen
Albert Leopold Friedrich Christian Sylvester Anno Macarius, Prince of Saxony, Duke of Saxony, Margrave of Meissen (31 December 1893 – 9 August 1968) was the
second son of Frederick Augustus III, the last reigning king of Saxony before the abolition of the monarchy in 1918. Upon his father's death in 1932, he became
the head of the Royal House of Saxony. He was Captain à la suite in the Royal Bulgarian Infantry, and Grand Master of the Order of the Rue Crown, and also a
Knight in the Order of the Black Eagle and Knight Grand Cross in the Sovereign Military Order of Malta. As head of the House of Wettin after 1932, he styled
himself as "Friedrich Christian, Margrave of Meissen".
</item 29>

<item 30>
Anna of Lorraine
Anna of Lorraine (25 July 1522 – 15 May 1568) was a princess of the House of Lorraine. She was Princess of Orange by her first marriage to René of Châlon, and
Duchess of Aarschot by her second marriage to Philippe II of Croÿ.
</item 30>

<item 31>
Alboin
Alboin was probably born in the 530s in Pannonia, the son of Audoin and his wife, Rodelinda. She may have been the niece of King Theodoric and betrothed to
Audoin through the mediation of Emperor Justinian. Like his father, Alboin was raised a pagan, although Audoin had at one point attempted to gain Byzantine
support against his neighbours by professing himself a Christian. Alboin took as his first wife the Christian Chlothsind, daughter of the Frankish King
Chlothar. This marriage, which took place soon after the death of the Frankish ruler Theudebald in 555, is thought to reflect Audoin's decision to distance
himself from the Byzantines, traditional allies of the Lombards, who had been lukewarm when it came to supporting Audoin against the Gepids. The new Frankish
alliance was important because of the Franks' known hostility to the Byzantine empire, providing the Lombards with more than one option.
</item 31>

<item 32>
Charles Goring, 2nd Earl of Norwich
Charles Goring, 2nd Earl of Norwich (1615 – 3 March 1671) was an English soldier and aristocrat, the second son of Sir George Goring. Like his father and
brother, he fought for the King in the English Civil War, being colonel of a regiment of horse at the Battle of Langport in 1645. After the death of his elder
brother, General Lord Goring in 1658, he was styled Lord Goring. He married Alice, relict of Thomas Baker esquire of Forest House (afterwards named Goring
House), in Leyton, Essex, the eldest daughter of Robert Leman of Brightwell, Suffolk in 1659, and inherited his father's estate and titles in 1663. The 2nd Earl
died without issue in 1671 and all his titles became extinct. His tomb is in the Parish Church of St Mary the Virgin, Leyton, then in the county of Essex.
</item 32>

<item 33>
Aegialeus (King of Argos)
Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and
Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the
Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of
grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne
following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and
been buried there
</item 33>

<item 34>
Textual criticism
Maas comments further that "A dictation revised by the author must be regarded as equivalent to an autograph manuscript". The lack of autograph manuscripts
applies to many cultures other than Greek and Roman. In such a situation, a key objective becomes the identification of the first exemplar before any split in
the tradition. That exemplar is known as the archetype. "If we succeed in establishing the text of [the archetype], the constitutio (reconstruction of the
original) is considerably advanced.
</item 34>

<item 35>
Anno Domini
On the continent of Europe, Anno Domini was introduced as the era of choice of the Carolingian Renaissance by the English cleric and scholar Alcuin in the late
eighth century. Its endorsement by Emperor Charlemagne and his successors popularizing the use of the epoch and spreading it throughout the Carolingian Empire
ultimately lies at the core of the system's prevalence. According to the Catholic Encyclopedia, popes continued to date documents according to regnal years for
some time, but usage of AD gradually became more common in Roman Catholic countries from the 11th to the 14th centuries. In 1422, Portugal became the last
Western European country to switch to the system begun by Dionysius. Eastern Orthodox countries only began to adopt AD instead of the Byzantine calendar in 1700
when Russia did so, with others adopting it in the 19th and 20th centuries.
</item 35>

<item 36>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 36>

<item 37>
Middle Ages
The ecclesiastical structure of the Roman Empire survived the movements and invasions in the west mostly intact, but the papacy was little regarded, and few of
the western bishops looked to the bishop of Rome for religious or political leadership. Many of the popes prior to 750 were more concerned with Byzantine
affairs and eastern theological controversies. The register, or archived copies of the letters, of Pope Gregory the Great (pope 590–604) survived, and of those
more than 850 letters, the vast majority were concerned with affairs in Italy or Constantinople. The only part of Western Europe where the papacy had influence
was Britain, where Gregory had sent the Gregorian mission in 597 to convert the Anglo-Saxons to Christianity. Irish missionaries were most active in Western
Europe between the 5th and the 7th centuries, going first to England and Scotland and then on to the continent. Under such monks as Columba (d. 597) and
Columbanus (d. 615), they founded monasteries, taught in Latin and Greek, and authored secular and religious works.
</item 37>

<item 38>
Mildrith
Mildrith was the daughter of King Merewalh of Magonsaete, a sub-kingdom of Mercia, and Domne Eafe (also sometimes named as Saint Eormenburga), herself the great
granddaughter of King Æthelberht of Kent, and as such appearing in the so-called Kentish Royal Legend.
</item 38>

<item 39>
Mercia
When Æthelflæd died in 918, Ælfwynn, her daughter by Æthelred, succeeded as 'Second Lady of the Mercians', but within six months Edward had deprived her of all
authority in Mercia and taken her into Wessex.
</item 39>

<item 40>
Petrus Ramus
Petrus Ramus (; Anglicized to Peter Ramus ; 1515 – 26 August 1572) was an influential French humanist, logician, and educational reformer. A Protestant convert,
he was one of the most prominent victims of the St. Bartholomew's Day massacre.
</item 40>

<item 41>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 41>

<item 42>
Middle Ages
Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and
comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de
geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth
(d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von
Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the
kings of England.
</item 42>

<item 43>
County of Ravensberg
After the War of the Jülich succession, in the Treaty of Xanten in 1614, the County of Ravensberg came to the Margraviate of Brandenburg, which became the
Kingdom of Prussia in 1701, and was administered within Minden-Ravensberg from 1719–1807, when it was dissolved during the Napoleonic Wars.
</item 43>

<item 44>
Athanasius of Alexandria
Conflict with Arius and Arianism as well as successive Roman emperors shaped Athanasius's career. In 325, at the age of 27, Athanasius began his leading role
against the Arians as his bishop's assistant during the First Council of Nicaea. Roman emperor Constantine the Great had convened the council in May–August 325
to address the Arian position that the Son of God, Jesus of Nazareth, is of a distinct substance from the Father. Three years after that council, Athanasius
succeeded his mentor as archbishop of Alexandria. In addition to the conflict with the Arians (including powerful and influential Arian churchmen led by
Eusebius of Nicomedia), he struggled against the Emperors Constantine, Constantius II, Julian the Apostate and Valens. He was known as "Athanasius Contra
Mundum" (Latin for Athanasius Against the World).
</item 44>

<item 45>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 45>

<item 46>
Saxon feud
The Saxon feud was a confrontation between the East Frisian Count Edzard I and George, Duke of Saxony in the years 1514-1517. The war took place predominantly
on East Frisian soil and destroyed large parts of the region.
</item 46>

<item 47>
Late Middle Ages
The main representatives of the new style, often referred to as ars nova as opposed to the ars antiqua, were the composers Philippe de Vitry and Guillaume de
Machaut. In Italy, where the Provençal troubadours had also found refuge, the corresponding period goes under the name of trecento, and the leading composers
were Giovanni da Cascia, Jacopo da Bologna and Francesco Landini. Prominent reformer of Orthodox Church music from the first half of 14th century was John
Kukuzelis; he also introduced a system of notation widely used in the Balkans in the following centuries.
</item 47>

<item 48>
Cherin
Cherin was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Porrex II and he was
succeeded by his three sons in turn, Fulgenius, Edadus, and Andragius.
</item 48>

<item 49>
Auctor
Auctor is Latin for author or originator. The term is used in Scholasticism for a "renowned scholar", and in biological taxonomy for the scientist describing a
species or other taxon. The term is widely replaced by author in English-language works.
</item 49>

<item 50>
Szlachta
In Lithuania Propria and in Samogitia prior to the creation of the Kingdom of Lithuania by Mindaugas, nobles were named die beste leuten in sources that were
written in German language. In the Lithuanian language nobles were named ponai. The higher nobility were named 'kunigai' or 'kunigaikščiai' (dukes)—i.e.,
loanword from Scandinavic konung. They were the established local leaders and warlords. During the development of the state they gradually became subordinated
to higher dukes, and later to the King of Lithuania. Because of expansion of Lithuanian duchy into lands of Ruthenia in the mid of 14th century a new term
appeared to denominate nobility bajorai—from Ruthenian (modern Ukrainian and Belarusian languages) бояре. This word to this day is used in Lithuanian language
to name nobility, not only for own, but also for nobility of other countries.
</item 50>

<item 51>
Aragorn
Aragorn II, son of Arathorn is a fictional character from J. R. R. Tolkien's legendarium. He is one of the main protagonists of "The Lord of the Rings". Aragorn
was a Ranger of the North, first introduced with the name Strider at Bree, as the Hobbits continued to call him throughout "The Lord of the Rings". He was
eventually revealed to be the heir of Isildur and rightful claimant to the thrones of Arnor and Gondor. He was also a confidant of Gandalf and an integral part
of the quest to destroy the One Ring and defeat the Dark Lord Sauron.
</item 51>

<item 52>
Eldol
Eldol () is a legendary king of Britain in Geoffrey of Monmouth's c. 1136 work "Historia Regum Britanniae" ("The History of the Kings of Britain").
</item 52>

<item 53>
Alboin
However, the "Prosopography of the Later Roman Empire" interprets events and sources differently, believing that Alboin married Chlothsind when already a king
in or shortly before 561, the year of Chlothar's death.
</item 53>

<item 54>
Heinrich Gross (rabbi)
Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a
pupil in rabbinical literature of Judah Aszod.
</item 54>

<item 55>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 55>

<item 56>
Catellus
Catellus () was a legendary king of the Britons, as recounted in Geoffrey of Monmouth's work "Historia Regum Britanniae". According to Geoffrey, he was the son
of King Gerennus and was succeeded by his son, Millus. In some versions of the "Brut y Brenhinedd", a series of Welsh versions of Geoffrey's "Historia",
Catellus is succeeded by his son Coel, who is then succeeded by his own son Porrex II.
</item 56>

<item 57>
Claus von Stauffenberg
The ancestral castle of the nobility was the last part of the title, which was Schenk Graf von Stauffenberg and used as part of the name. The Stauffenberg
family is one of the oldest and most distinguished aristocratic Catholic families of southern Germany. Among his maternal Protestant ancestors were several
famous Prussians, including Field Marshal August von Gneisenau.On 11 November 1919, a new constitutional law, as part of the Weimar Republic, abolished the
privileges of nobility. Article 109 also stated, "Legal privileges or disadvantages based on birth or social standing are to be abolished. Noble titles form
part of the name only; noble titles may not be granted any more."
</item 57>

<item 58>
Kingdom of Bohemia
After the dissolution of the Holy Roman Empire in 1806, the territory became part of the Habsburg Austrian Empire, and subsequently the Austro-Hungarian Empire
from 1867. Bohemia retained its name and formal status as a separate Kingdom of Bohemia until 1918, known as a crown land within the Austro-Hungarian Empire,
and its capital Prague was one of the empire's leading cities. The Czech language (called the Bohemian language in English usage until the 19th century) was the
main language of the Diet and the nobility until 1627 (after the Bohemian Revolt was suppressed). German was then formally made equal with Czech and eventually
prevailed as the language of the Diet until the Czech National Revival in the 19th century. German was also widely used as the language of administration in
many towns after the return of Germans immigrated and populated some areas of the country in the 13th century after the Migration Period. The royal court used
the Czech, Latin, and German languages, depending on the ruler and period.
</item 58>

<item 59>
Old English
Old English is a West Germanic language, developing out of Ingvaeonic (also known as North Sea Germanic) dialects from the 5th century. It came to be spoken
over most of the territory of the Anglo-Saxon kingdoms which became the Kingdom of England. This included most of present-day England, as well as part of what
is now southeastern Scotland, which for several centuries belonged to the Anglo-Saxon kingdom of Northumbria. Other parts of the island – Wales and most of
Scotland – continued to use Celtic languages, except in the areas of Scandinavian settlements where Old Norse was spoken. Celtic speech also remained
established in certain parts of England: Medieval Cornish was spoken all over Cornwall and in adjacent parts of Devon, while Cumbric survived perhaps to the
12th century in parts of Cumbria, and Welsh may have been spoken on the English side of the Anglo-Welsh border. Norse was also widely spoken in the parts of
England which fell under Danish law.
</item 59>

<item 60>
Roman (given name)
Roman is a male first name. It has distant origins dating back to the Roman Empire and the Latin language. It comes from the Latin word ``romanus '', which
means`` of Rome''. In this initial sense, the title ``Roman ''means`` a citizen of the Roman Empire'', a man of Roman (or Byzantine) culture, Latin or Greek.
The name day festival for Roman may take place on different days depending on the country.
</item 60>

<item 61>
Johannes Schüssler
The first edition of any of the works of Josephus consists of the fourth-century Latin translation of The Jewish War ascribed to Rufinus, and the sixth-century
translation of the Jewish Antiquities made at the behest of Cassiodorus. Printed only 14 years after Gutenberg's Bible, it is the first dated book of the
printer J. Schüssler in Augsburg.
</item 61>

<item 62>
Normans
The Normans (Norman: Nourmands; French: Normands; Latin: Normanni) were the people who in the 10th and 11th centuries gave their name to Normandy, a region in
France. They were descended from Norse ("Norman" comes from "Norseman") raiders and pirates from Denmark, Iceland and Norway who, under their leader Rollo,
agreed to swear fealty to King Charles III of West Francia. Through generations of assimilation and mixing with the native Frankish and Roman-Gaulish
populations, their descendants would gradually merge with the Carolingian-based cultures of West Francia. The distinct cultural and ethnic identity of the
Normans emerged initially in the first half of the 10th century, and it continued to evolve over the succeeding centuries.
</item 62>

<item 63>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 63>

<item 64>
Reuss-Ebersdorf
Following the death of Count Heinrich X of Reuss-Lobenstein in 1671, Reuss-Lobenstein was ruled jointly by his three sons Heinrich III, Heinrich VIII and
Heinrich X. In 1678 Reuss-Lobenstein was partitioned with Heinrich III remaining Count of Reuss-Lobenstein, Heinrich VIII becoming Count of Reuss-Hirschberg and
Heinrich X becoming the Count of Reuss-Ebersdorf.
</item 64>

<item 65>
Czech language
Around the sixth century AD, a tribe of Slavs arrived in a portion of Central Europe. According to legend they were led by a hero named Čech, from whom the word
"Czech" derives. The ninth century brought the state of Great Moravia, whose first ruler (Rastislav of Moravia) invited Byzantine ruler Michael III to send
missionaries in an attempt to reduce the influence of East Francia on religious and political life in his country. These missionaries, Constantine and
Methodius, helped to convert the Czechs from traditional Slavic paganism to Christianity and established a church system. They also brought the Glagolitic
alphabet to the West Slavs, whose language was previously unwritten. This language, later known as Proto-Czech, was beginning to separate from its fellow West
Slavic hatchlings Proto-Slovak, Proto-Polish and Proto-Sorbian. Among other features, Proto-Czech was marked by its ephemeral use of the voiced velar fricative
consonant (/ɣ/) and consistent stress on the first syllable.
</item 65>

<item 66>
Robert Fitz Richard
Robert Fitz Richard (1064–1136) was an Anglo-Norman feudal baron of Little Dunmow, Essex and constable of Baynard's Castle in the City of London. His feudal
barony, the caput of which was at Little Dunmow in Essex, was granted to him by the king after it had been forfeited in 1110 by William Baynard, whose
grandfather Ralph Baynard was the first holder and the builder of Baynard's Castle in the City of London.
</item 66>

<item 67>
Vibullia Alcia Agrippina
Herodes Atticus with his wife, the Roman Aristocrat Aspasia Annia Regilla, had erected a great outdoor nymphaeum (a monumental fountain) at Olympia, Greece. The
monumental fountain features statues and honors members of the ruling imperial family, relatives of Herodes Atticus and his wife. Among the statues is a statue
of Vibullia. The statue bust of Vibullia is on display at the Archaeological Museum of Olympia.
</item 67>

<item 68>
Aleran
Aleran was the Count of Barcelona from 848 to 852. He was also Count of Empúries and Roussillon and Margrave of Septimania together with Isembart from 849 or
850 to 852.
</item 68>

<item 69>
Dialect
The Low German varieties spoken in Germany are often counted among the German dialects. This reflects the modern situation where they are roofed by standard
German. This is different from the situation in the Middle Ages when Low German had strong tendencies towards an ausbau language.
</item 69>

<item 70>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 70>

<item 71>
Carantania
In 828, Carantania finally became a margraviate of the Carolingian Empire. The local princes were deposed for following the anti-Frankish rebellion of the Lower
Pannonian prince Ljudevit Posavski and replaced by a Germanic (primarily Bavarian) ascendancy. By the 843 Treaty of Verdun, it passed into the hands of Louis
the German (804–876) who, according to the "Annales Fuldenses" (863), gave the title of a "prefect of the Carantanians" ("praelatus Carantanis") to his eldest
son Carloman. In 887 Arnulf of Carinthia (850–899), a grandson of Louis the German, assumed his title of King of the East Franks and became the first Duke of
Carinthia.
</item 71>

<item 72>
Rhine
The Romans kept eight legions in five bases along the Rhine. The actual number of legions present at any base or in all, depended on whether a state or threat
of war existed. Between about AD 14 and 180, the assignment of legions was as follows: for the army of Germania Inferior, two legions at Vetera (Xanten), I
Germanica and XX Valeria (Pannonian troops); two legions at oppidum Ubiorum ("town of the Ubii"), which was renamed to Colonia Agrippina, descending to Cologne,
V Alaudae, a Celtic legion recruited from Gallia Narbonensis and XXI, possibly a Galatian legion from the other side of the empire.
</item 72>

<item 73>
Heinrich Lossow
Heinrich Lossow's father was Arnold Hermann Lossow, a Bremen sculptor. His father moved to Munich in 1820 to study under Ernst Mayer. In Munich, Arnold Hermann
Lossow married and had three children: Carl Lossow in 1835, Friedrich Lossow in 1837, and Heinrich Lossow in 1843. The three boys had an affinity for art; Carl
became a historical painter, while Friedrich became a wildlife painter. Heinrich would outlive all of his siblings.
</item 73>

<item 74>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 74>

<item 75>
Religion in ancient Rome
In the wake of religious riots in Egypt, the emperor Decius decreed that all subjects of the Empire must actively seek to benefit the state through witnessed
and certified sacrifice to "ancestral gods" or suffer a penalty: only Jews were exempt. Decius' edict appealed to whatever common mos maiores might reunite a
politically and socially fractured Empire and its multitude of cults; no ancestral gods were specified by name. The fulfillment of sacrificial obligation by
loyal subjects would define them and their gods as Roman. Roman oaths of loyalty were traditionally collective; the Decian oath has been interpreted as a design
to root out individual subversives and suppress their cults, but apostasy was sought, rather than capital punishment. A year after its due deadline, the edict
expired.
</item 75>

<item 76>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 76>

<item 77>
Rotrude
Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to
Hildegard.
</item 77>

<item 78>
Bible translations into English
The first complete Roman Catholic Bible in English was the Douay -- Rheims Bible, of which the New Testament portion was published in Rheims in 1582 and the Old
Testament somewhat later in Douay in Gallicant Flanders. The Old Testament was completed by the time the New Testament was published, but due to extenuating
circumstances and financial issues was not published until nearly three decades later, in two editions, the first released in 1609, and the rest of the OT in
1610. In this version, the seven deuterocanonical books are mingled with the other books, rather than kept separate in an appendix.
</item 78>

<item 79>
Švitrigaila
Švitrigaila was born to Algirdas, Grand Duke of Lithuania, and his second wife Uliana of Tver. His date of birth is unknown, but it is believed that he was the
youngest or second youngest son of Algirdas. He first appeared in politics in October 1382 when he witnessed the Treaty of Dubysa between his elder brother
Jogaila and the Teutonic Knights. Historians believe that would indicate that at the time Švitrigaila was no younger than 12 which would put his date of birth
sometime before 1370. In a complaint submitted to the Council of Florence, Švitrigaila claimed that he and Jogaila were favorite sons of Algirdas. Before his
death in 1377, Algirdas transferred his throne to Jogaila but made him swear to make Švitrigaila his heir. Jogaila's representatives did not outright deny the
arrangement and instead claimed that it had been modified by mutual agreement between the brothers.
</item 79>

<item 80>
Roman conquest of Britain
The Roman conquest of Britain was a gradual process, beginning effectively in AD 43 under Emperor Claudius, whose general Aulus Plautius served as first
governor of Roman Britain (Latin: Britannia). Great Britain had already frequently been the target of invasions, planned and actual, by forces of the Roman
Republic and Roman Empire. In common with other regions on the edge of the empire, Britain had enjoyed diplomatic and trading links with the Romans in the
century since Julius Caesar's expeditions in 55 and 54 BC, and Roman economic and cultural influence was a significant part of the British late pre-Roman Iron
Age, especially in the south.
</item 80>

<item 81>
Karl Popper
He worked in street construction for a short amount of time, but was unable to cope with the heavy labour. Continuing to attend university as a guest student,
he started an apprenticeship as cabinetmaker, which he completed as a journeyman. He was dreaming at that time of starting a daycare facility for children, for
which he assumed the ability to make furniture might be useful. After that he did voluntary service in one of psychoanalyst Alfred Adler's clinics for children.
In 1922, he did his matura by way of a second chance education and finally joined the University as an ordinary student. He completed his examination as an
elementary teacher in 1924 and started working at an after-school care club for socially endangered children. In 1925, he went to the newly founded
Pädagogisches Institut and continued studying philosophy and psychology. Around that time he started courting Josefine Anna Henninger, who later became his
wife.
</item 81>

<item 82>
Porrex II
Porrex II was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Millus and he was
succeeded by his son, Cherin.
</item 82>

<item 83>
Richard Rawle
Richard Rawle was born in 1812 and educated at Trinity College, Cambridge. After graduation, he was ordained in 1839 and accepted the rectory of Cheadle,
Staffordshire. From 1847 to 1864 he was Principal of Codrington College Barbados and then (until his elevation to the Episcopate) Vicar of Tamworth. He died on
10 May 1889.
</item 83>

<item 84>
Germans
By the Middle Ages, large numbers of Jews lived in the Holy Roman Empire and had assimilated into German culture, including many Jews who had previously
assimilated into French culture and had spoken a mixed Judeo-French language. Upon assimilating into German culture, the Jewish German peoples incorporated
major parts of the German language and elements of other European languages into a mixed language known as Yiddish. However tolerance and assimilation of Jews
in German society suddenly ended during the Crusades with many Jews being forcefully expelled from Germany and Western Yiddish disappeared as a language in
Germany over the centuries, with German Jewish people fully adopting the German language.
</item 84>

<item 85>
Fastrada
Fastrada became the third wife of Charlemagne, marrying him in October 783 at Worms, Germany, a few months after Queen Hildegard’s death. A probable reason
behind the marriage was to solidify a Frankish alliance east of the Rhine when Charles was still fighting the Saxons.
</item 85>

<item 86>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 86>

<item 87>
Palermo
As the Roman Empire was falling apart, Palermo fell under the control of several Germanic tribes. The first were the Vandals in 440 AD under the rule of their
king Geiseric. The Vandals had occupied all the Roman provinces in North Africa by 455 establishing themselves as a significant force. They acquired Corsica,
Sardinia and Sicily shortly afterwards. However, they soon lost these newly acquired possessions to the Ostrogoths. The Ostrogothic conquest under Theodoric the
Great began in 488; Theodoric supported Roman culture and government unlike the Germanic Goths. The Gothic War took place between the Ostrogoths and the Eastern
Roman Empire, also known as the Byzantine Empire. Sicily was the first part of Italy to be taken under control of General Belisarius who was commissioned by
Eastern Emperor. Justinian I solidified his rule in the following years.
</item 87>

<item 88>
Vilhelm Aubert
Vilhelm Aubert was born in Kristiania in 1922. He was the older brother of mathematician Karl Egil Aubert, born 1924. Vilhelm Aubert enrolled at the University
of Oslo in 1940, the same year as Norway was invaded by Germany as a part of the Second World War. Aubert became a member of the illegal intelligence
organization XU.
</item 88>

<item 89>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 89>

<item 90>
Aadorp
Aadorp is a village on the northern side of Almelo, Netherlands with a population of about 1500; it has been part of the Almelo municipality since 2001. The
villagers of Aadorp are very close, since there are so few of them. The central meeting point in Aadorp is the Aahoes, which consists of a meeting hall, and a
small barbershop. Also, Aadorp has recreation areas including soccer fields and more. For anything else Aadorp villagers must go to one of the neighboring
towns.
</item 90>

<item 91>
Paul Leo
Paul Leo was the youngest son of the Classical Philologist Friedrich Leo (1851-1914) and Cécile Leo née Hensel (1858-1928). Both parents came from families who
were assimilated German Jews, having converted to Lutheranism in the early 19th century. After the death of their father, the family lived in reduced
circumstances that were made worse by the Depression of the 1920s.
</item 91>

<item 92>
Thuringia
During the Middle Ages, Thuringia was situated at the border between Germanic and Slavic territories, marked by the Saale river. The Ostsiedlung movement led to
the assimilation of Slavic people between the 11th and the 13th century under German rule. The population growth increased during the 18th century and stayed
high until World War I, before it slowed within the 20th century and changed to a decline since 1990. Since the beginning of Urbanisation around 1840, the
Thuringian cities have higher growth rates resp. smaller rates of decline than rural areas (many villages lost half of their population since 1950, whereas the
biggest cities (Erfurt and Jena) keep growing).
</item 92>

<item 93>
Athanasius of Alexandria
After the death of the replacement bishop Gregory in 345, Constans used his influence to allow Athanasius to return to Alexandria in October 345, amidst the
enthusiastic demonstrations of the populace. This began a "golden decade" of peace and prosperity, during which time Athanasius assembled several documents
relating to his exiles and returns from exile in the Apology Against the Arians. However, upon Constans's death in 350, another civil war broke out, which left
pro-Arian Constantius as sole emperor. An Alexandria local council in 350 replaced (or reaffirmed) Athanasius in his see.
</item 93>

<item 94>
Albert Order
The Albert Order () was created on 31 December 1850 by King Frederick Augustus II of Saxony to commemorate Albert III, Duke of Saxony (known as Albert the
Bold). It was to be awarded to anyone who had served the state well, for civil virtue, science and art.
</item 94>

<item 95>
Utrecht
The fortified city temporarily fell to the French invasion in 1672 (the Disaster Year); where the French invasion was only stopped west of Utrecht at the Old
Hollandic Waterline. In 1674, only two years after the French left, the centre of Utrecht was struck by a tornado. The halt to building before construction of
flying buttresses in the 15th century now proved to be the undoing of the central section of the cathedral of St Martin church which collapsed; creating the
current Dom square between the tower and choir. In 1713, Utrecht hosted one of the first international peace negotiations when the Treaty of Utrecht settled the
War of the Spanish Succession. Since 1723 Utrecht became the centre of the non-Roman Old Catholic Churches in the world.
</item 95>

<item 96>
The Woman in the Advocate's Gown
The Woman in the Advocate's Gown (German: Die Frau im Talar) is a 1929 Norwegian-German silent drama film directed by Adolf Trotz and starring Aud Egede-Nissen,
Paul Richter and Fritz Kortner. A female lawyer commits suicide after discovering the forgery case she is prosecuting had been committed by her own father.
</item 96>

<item 97>
Julia the Younger
Julia the Younger was not a member of the Julian gens by birth: being the daughter of Marcus Vipsanius Agrippa made her a "Vipsania Agrippina" by birth,
although there are no contemporary sources that show that that name was ever used for her. She came to belong to the household of the Julio-Claudian dynasty as
she was raised and instructed by her maternal grandfather Augustus. Further, Augustus adopted Tiberius as his son (and heir), while Tiberius was remarried to
Julia the Elder. Augustus became something of a "paternal" grandfather to Julia the Elder's children, too, including Julia the Younger. A "formal" adoption "in
the family of the Caesars" among the offspring of Agrippa and Julia the Elder is however only recorded regarding Vipsania Julia's brothers Gaius Vipsanius
Agrippa—hence Gaius Julius Caesar—and Lucius Vipsanius Agrippa—hence Lucius Julius Caesar.
</item 97>

<item 98>
Mildgyth
Saint Mildgyth (or Mildgytha) () (died 676) was the youngest daughter of Merewalh, king of Mercia and Saint Eormenburh. She was the youngest sister of Saint
Mildburh of Wenlock and Saint Mildrith. The three sisters have been likened to the three theological virtues: Mildburh to faith, Mildgyth to hope, and Mildrith
to charity.
</item 98>

<item 99>
Peredurus
Peredurus () is a legendary king of the Britons in Geoffrey of Monmouth's pseudohistorical chronicle "Historia Regum Britanniae". According to Geoffrey, he was
the youngest son of King Morvidus and brother of Gorbonianus, Archgallo, Elidurus, and Ingenius.
</item 99>

<item 100>
Second Utrecht Civil War
The Second Utrecht Civil War took place between 1481 and 1483. It was a war between factions of the population of the Bishopric of Utrecht, influenced by the
ongoing Hook and Cod wars in Holland. It was also a battle for control over Utrecht between the Dukes of Burgundy in the person of ruling Bishop David of
Burgundy, and the Duchy of Cleves who wanted to replace him by Engelbert of Cleves.
</item 100>
=== END ITEM id=c3648cd8f737a357 ===
