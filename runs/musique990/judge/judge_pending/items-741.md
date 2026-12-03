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

This file has 3 items.

=== ITEM id=ad34f32de5681547 ===
Gold sentences and facts:
Sentence 0: Gagosian is a contemporary art gallery owned and directed by Larry Gagosian. The gallery exhibits some of the most influential artists of the 20th and 21st centuries. There are 16 gallery spaces: five in New York; three in London; two in Paris; one each in Basel, Beverly Hills, San Francisco, Rome, Athens, Geneva and Hong Kong.
  Fact 0.0: Gagosian is a contemporary art gallery.
  Fact 0.1: Gagosian is owned and directed by Larry Gagosian.
  Fact 0.2: The Gagosian gallery exhibits some of the most influential artists of the 20th and 21st centuries.
  Fact 0.3: There are 16 Gagosian gallery spaces.
  Fact 0.4: Five Gagosian gallery spaces are in New York.
  Fact 0.5: Three Gagosian gallery spaces are in London.
  Fact 0.6: Two Gagosian gallery spaces are in Paris.
  Fact 0.7: One Gagosian gallery space each is in Basel, Beverly Hills, San Francisco, Rome, Athens, Geneva and Hong Kong.
Sentence 1: The Final Testament of the Holy Bible is a novel written by James Frey, published by Gagosian Gallery in 2011. The book is published in the UK by John Murray with the shortened title "The Final Testament".
  Fact 1.0: The Final Testament of the Holy Bible is a novel written by James Frey.
  Fact 1.1: The Final Testament of the Holy Bible was published by Gagosian Gallery in 2011.
  Fact 1.2: The book is published in the UK by John Murray.
  Fact 1.3: The UK edition has the shortened title "The Final Testament".

Retrieved items:
<item 1>
Joseph Smith
Joseph Smith Jr. (December 23, 1805 -- June 27, 1844) was an American religious leader and founder of Mormonism and the Latter Day Saint movement. When he was
twenty - four, Smith published the Book of Mormon. By the time of his death fourteen years later, he had attracted tens of thousands of followers and founded a
religious culture that continues to the present.
</item 1>

<item 2>
King James Version
The King James Version (KJV), also known as the King James Bible (KJB) or simply the Authorized Version (AV), is an English translation of the Christian Bible
for the Church of England, begun in 1604 and completed / published in 1611. The books of the King James Version include the 39 books of the Old Testament, an
intertestamental section containing 14 books of the Apocrypha, and the 27 books of the New Testament.
</item 2>

<item 3>
Jehovah's Witnesses
Jehovah's Witnesses believe their religion is a restoration of first-century Christianity. Doctrines of Jehovah's Witnesses are established by the Governing
Body, which assumes responsibility for interpreting and applying scripture. The Governing Body does not issue any single, comprehensive "statement of faith",
but prefers to express its doctrinal position in a variety of ways through publications published by the Watch Tower Society. Their publications teach that
doctrinal changes and refinements result from a process of progressive revelation, in which God gradually reveals his will and purpose, and that such
enlightenment or "new light" results from the application of reason and study, the guidance of the holy spirit, and direction from Jesus Christ and angels. The
Society also teaches that members of the Governing Body are helped by the holy spirit to discern "deep truths", which are then considered by the entire
Governing Body before it makes doctrinal decisions. The religion's leadership, while disclaiming divine inspiration and infallibility, is said to provide
"divine guidance" through its teachings described as "based on God's Word thus ... not from men, but from Jehovah."
</item 3>

<item 4>
King James Version
In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals
were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
</item 4>

<item 5>
James Kleist
Kleist joined with Joseph Lilly, C.M., to produce a more modern English translation of the Bible than the Douai Bible then in common usage among Catholics.
Under their editorship the work was laid to produce to the "Kleist-Lilly" translation, published posthumously in 1954, although work was completed by Christmas
1948. It never gained widespread acceptance, though, and was later totally supplanted by the translations produced by the Confraternity of Christian Doctrine,
which culminated in the publication of the New American Bible in 1970.
</item 5>

<item 6>
King James Version
It was first printed by Robert Barker, the King's Printer, and was the third translation into English approved by the English Church authorities: The first had
been the Great Bible, commissioned in the reign of King Henry VIII (1535), and the second had been the Bishops' Bible, commissioned in the reign of Queen
Elizabeth I (1568). In January 1604, King James I convened the Hampton Court Conference, where a new English version was conceived in response to the problems
of the earlier translations perceived by the Puritans, a faction of the Church of England. The translation is noted for its ``majesty of style '', and has been
described as one of the most important books in English culture and a driving force in the shaping of the English - speaking world.
</item 6>

<item 7>
History of books
The first printing of books started in China and was during the Tang Dynasty (618 -- 907), but exactly when is not known. The oldest extant printed book is a
Tang Dynasty work of the Diamond Sutra and dates back to 868. When the Italian Catholic missionary Matteo Ricci visited Ming China, he wrote that there were
``exceedingly large numbers of books in circulation ''and noted that they were sold at very low prices.
</item 7>

<item 8>
Thomas Harrison (translator)
Thomas Harrison (1555, London – 1631) was an English Puritan scholar, a Vice-Master of Trinity College, Cambridge, and one of the translators for the King James
Version of the Bible.
</item 8>

<item 9>
Baptists
During the Protestant Reformation, the Church of England (Anglicans) separated from the Roman Catholic Church. There were some Christians who were not content
with the achievements of the mainstream Protestant Reformation. There also were Christians who were disappointed that the Church of England had not made
corrections of what some considered to be errors and abuses. Of those most critical of the Church's direction, some chose to stay and try to make constructive
changes from within the Anglican Church. They became known as "Puritans" and are described by Gourley as cousins of the English Separatists. Others decided they
must leave the Church because of their dissatisfaction and became known as the Separatists.
</item 9>

<item 10>
Bible translations into English
Early Modern English Bible translations are of between about 1500 and 1800, the period of Early Modern English. This, the first major period of Bible
translation into the English language, began with the introduction of the Tyndale Bible. The first complete edition of his New Testament was in 1526. Tyndale
used the Greek and Hebrew texts of the New Testament (NT) and Old Testament (OT) in addition to Jerome's Latin translation. He was the first translator to use
the printing press -- this enabled the distribution of several thousand copies of his New Testament translation throughout England. Tyndale did not complete his
Old Testament translation. The first printed English translation of the whole bible was produced by Miles Coverdale in 1535, using Tyndale's work together with
his own translations from the Latin Vulgate or German text. After much scholarly debate it is concluded that this was printed in Antwerp and the colophon gives
the date as 4th October 1535. This first edition was adapted by Coverdale for his first ``authorised version '', known as the Great Bible, of 1539.
</item 10>

<item 11>
Psalter of Saint Louis
The Paris Psalter of St. Louis (Bibliothèque nationale de France MS Latin 10525) was made for Louis sometime between the death of his mother Blanche of Castile
in 1253 and his death in 1270. Done in the elaborate Rayonnant style and richly gilded, the manuscript contains 78 miniatures of Old Testament scenes starting
at the story of Cain and Abel and ending with the coronation of Saul, a calendar of feast days, prayers and the 150 psalms. The psalter is in excellent
condition and considered a relic of Louis IX, who was canonized in 1297.
</item 11>

<item 12>
Protestantism
The use of the phrases as summaries of teaching emerged over time during the Reformation, based on the overarching principle of sola scriptura (by scripture
alone). This idea contains the four main doctrines on the Bible: that its teaching is needed for salvation (necessity); that all the doctrine necessary for
salvation comes from the Bible alone (sufficiency); that everything taught in the Bible is correct (inerrancy); and that, by the Holy Spirit overcoming sin,
believers may read and understand truth from the Bible itself, though understanding is difficult, so the means used to guide individual believers to the true
teaching is often mutual discussion within the church (clarity).
</item 12>

<item 13>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 13>

<item 14>
Is Genesis History?
Del Tackett, the creator of Focus on the Family's ``The Truth Project '', narrates the film. The goal of Is Genesis History? is to make`` a positive case that
the Bible is historically reliable'' through looking at the differing views of and questions concerning the origin of Earth, the universe, and man. Interviewing
thirteen creation scientists, the narrator of the film argues that Genesis does portray real historical events. Other speakers include George Grant, Paul
Nelson, Douglas Petrovich, Marcus R. Ross, Andrew A. Snelling, and Kurt Wise.
</item 14>

<item 15>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 15>

<item 16>
Bible translations into English
Other early printed versions were the Geneva Bible (1560), notable for being the first Bible divided into verses; the Bishop's Bible (1568), which was an
attempt by Elizabeth I to create a new authorised version; and the Authorized King James Version of 1611.
</item 16>

<item 17>
Jehovah's Witnesses
As of August 2015, Jehovah's Witnesses report an average of 8.2 million publishers—the term they use for members actively involved in preaching—in 118,016
congregations. In 2015, these reports indicated over 1.93 billion hours spent in preaching and "Bible study" activity. Since the mid-1990s, the number of peak
publishers has increased from 4.5 million to 8.2 million. In the same year, they conducted "Bible studies" with over 9.7 million individuals, including those
conducted by Witness parents with their children. Jehovah's Witnesses estimate their current worldwide growth rate to be 1.5% per year.
</item 17>

<item 18>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 18>

<item 19>
Biblical apocrypha
Although the term apocrypha had been in use since the 5th century, it was in Luther's Bible of 1534 that the Apocrypha was first published as a separate
intertestamental section. To this date, the Apocrypha is ``included in the lectionaries of Anglican and Lutheran Churches. ''Moreover, the Revised Common
Lectionary, in use by most mainline Protestants including Methodists and Moravians, lists readings from the Apocrypha in the liturgical kalendar, although
alternate Old Testament scripture lessons are provided.
</item 19>

<item 20>
Codex Alexandrinus
The Codex Alexandrinus (London, British Library, MS Royal 1. D. V-VIII; Gregory-Aland no. A or 02, Soden δ 4) is a fifth-century manuscript of the Greek Bible,
containing the majority of the Septuagint and the New Testament. It is one of the four Great uncial codices. Along with the Codex Sinaiticus and the Vaticanus,
it is one of the earliest and most complete manuscripts of the Bible. Brian Walton assigned Alexandrinus the capital Latin letter A in the Polyglot Bible of
1657. This designation was maintained when the system was standardized by Wettstein in 1751. Thus, Alexandrinus held the first position in the manuscript list.
</item 20>

<item 21>
Humanism
After 1517, when the new invention of printing made these texts widely available, the Dutch humanist Erasmus, who had studied Greek at the Venetian printing
house of Aldus Manutius, began a philological analysis of the Gospels in the spirit of Valla, comparing the Greek originals with their Latin translations with a
view to correcting errors and discrepancies in the latter. Erasmus, along with the French humanist Jacques Lefèvre d'Étaples, began issuing new translations,
laying the groundwork for the Protestant Reformation. Henceforth Renaissance humanism, particularly in the German North, became concerned with religion, while
Italian and French humanism concentrated increasingly on scholarship and philology addressed to a narrow audience of specialists, studiously avoiding topics
that might offend despotic rulers or which might be seen as corrosive of faith. After the Reformation, critical examination of the Bible did not resume until
the advent of the so-called Higher criticism of the 19th-century German Tübingen school.
</item 21>

<item 22>
Bible translations into Greek
The first known translation of the Bible into Greek is called the Septuagint (LXX; 3rd -- 1st centuries BC). The LXX was written in Koine Greek. It contains the
Hebrew Bible translated from Hebrew and Aramaic. It also includes several other documents which are considered to have differing levels of authority by various
Christian churches. Some of these other documents are believed to have been written originally in Greek.
</item 22>

<item 23>
Pope Paul VI
Paul VI supported the new-found harmony and cooperation with Protestants on so many levels. When Cardinal Augustin Bea went to see him for permission for a
joint Catholic-Protestant translation of the Bible with Protestant Bible societies, the pope walked towards him and exclaimed, "as far as the cooperation with
Bible societies is concerned, I am totally in favour." He issued a formal approval on Pentecost 1967, the feast on which the Holy Spirit descended on the
Christians, overcoming all linguistic difficulties, according to Christian tradition.
</item 23>

<item 24>
Russian Synodal Bible
The Russian Synodal Bible (Russian: Синодальный перевод, The Synodal Translation) is a Russian non-Church Slavonic translation of the Bible commonly used by the
Russian Orthodox Church, Russian Baptists and other Protestant as well as Roman Catholic communities in Russia.
</item 24>

<item 25>
Westminster Abbey
Until the 19th century, Westminster was the third seat of learning in England, after Oxford and Cambridge. It was here that the first third of the King James
Bible Old Testament and the last half of the New Testament were translated. The New English Bible was also put together here in the 20th century. Westminster
suffered minor damage during the Blitz on 15 November 1940.
</item 25>

<item 26>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 26>

<item 27>
Translation
One of the first recorded instances of translation in the West was the rendering of the Old Testament into Greek in the 3rd century BCE. The translation is
known as the "Septuagint", a name that refers to the seventy translators (seventy-two, in some versions) who were commissioned to translate the Bible at
Alexandria, Egypt. Each translator worked in solitary confinement in his own cell, and according to legend all seventy versions proved identical. The Septuagint
became the source text for later translations into many languages, including Latin, Coptic, Armenian and Georgian.
</item 27>

<item 28>
Petrus Ramus
Petrus Ramus (; Anglicized to Peter Ramus ; 1515 – 26 August 1572) was an influential French humanist, logician, and educational reformer. A Protestant convert,
he was one of the most prominent victims of the St. Bartholomew's Day massacre.
</item 28>

<item 29>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 29>

<item 30>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 30>

<item 31>
Bible translations into English
The first complete Roman Catholic Bible in English was the Douay -- Rheims Bible, of which the New Testament portion was published in Rheims in 1582 and the Old
Testament somewhat later in Douay in Gallicant Flanders. The Old Testament was completed by the time the New Testament was published, but due to extenuating
circumstances and financial issues was not published until nearly three decades later, in two editions, the first released in 1609, and the rest of the OT in
1610. In this version, the seven deuterocanonical books are mingled with the other books, rather than kept separate in an appendix.
</item 31>

<item 32>
Protestantism
As the Reformers wanted all members of the church to be able to read the Bible, education on all levels got a strong boost. By the middle of the eighteenth
century, the literacy rate in England was about 60 per cent, in Scotland 65 per cent, and in Sweden eight of ten men and women were able to read and to write.
Colleges and universities were founded. For example, the Puritans who established Massachusetts Bay Colony in 1628 founded Harvard College only eight years
later. About a dozen other colleges followed in the 18th century, including Yale (1701). Pennsylvania also became a centre of learning.
</item 32>

<item 33>
Barnabas
Although the date, place, and circumstances of his death are historically unverifiable, Christian tradition holds that Barnabas was martyred at Salamis, Cyprus,
in 61 AD. He is traditionally identified as the founder of the Cypriot Orthodox Church. The feast day of Barnabas is celebrated on June 11.
</item 33>

<item 34>
Princeps pastorum
Princeps pastorum (Latin for 'Prince of the shepherds') is the title of an encyclical letter promulgated by Pope John XXIII on 28 November 1959. It is derived
from a biblical passage: I Peter 5:4. In its English translation the letter opens with the phrase "On the day when "the Prince of the shepherds" entrusted to Us
His lambs and sheep". It refers to Jesus Christ.
</item 34>

<item 35>
Bible translations into Greek
The New Testament part of the Christian Bible was originally written in Koine Greek, as most of the Church and scholars believe, and is therefore not a
translation (notwithstanding that some reference material may have been from Aramaic). However, like other living languages, the Greek language has developed
over time. Therefore, various translations have been completed over the centuries to make it easier for Greek speakers to understand Holy Scripture.
Translations of the Old Testament, which is the other part of the Christian Bible, have been completed for similar reasons.
</item 35>

<item 36>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 36>

<item 37>
Rajyasamacharam
Rajyasamacharam Editor Dr. Herman Gundert First issue June 1847 Final issue December 1850 Company Basal Evangelical Mission society (BMS) Country India Based in
Illikkunnu
</item 37>

<item 38>
Johannes Schüssler
The first edition of any of the works of Josephus consists of the fourth-century Latin translation of The Jewish War ascribed to Rufinus, and the sixth-century
translation of the Jewish Antiquities made at the behest of Cassiodorus. Printed only 14 years after Gutenberg's Bible, it is the first dated book of the
printer J. Schüssler in Augsburg.
</item 38>

<item 39>
The Message (Bible)
The Message: The Bible in Contemporary Language was created by Eugene H. Peterson and published in segments from 1993 to 2002. It is an idiomatic translation of
the original languages of the Bible. The Message was translated by Peterson from the original languages. It is a highly idiomatic translation, using
contemporary slang from the US rather than a more neutral International English, and it falls on the extreme dynamic end of the dynamic and formal equivalence
spectrum.
</item 39>

<item 40>
Jacques Duchaussoy
Jacques Duchaussoy is a French author of books on religion and literature. Among his works are "Bacon, Shakespeare ou Saint-Germain" (1962), a non-fiction book
that discussed the possibility of Francis Bacon ghost writing for Shakespeare and Cervantes; "Le Bestiaire divin ou la Symbolique des animaux" (1993, ); and "La
tradition primordiale dans les religions" (1990, ). He also wrote for the magazine "Atlantis.
</item 40>

<item 41>
The Message (Bible)
The Message: The Bible in Contemporary Language was created and translated by Eugene H. Peterson and published in segments from 1993 to 2002. It is an idiomatic
translation of the original languages of the Bible. The Message was translated by Peterson from the original languages. It is a highly idiomatic translation,
using contemporary slang from the US rather than a more neutral International English, and it falls on the extreme dynamic end of the dynamic and formal
equivalence spectrum.
</item 41>

<item 42>
Textual criticism
Maas comments further that "A dictation revised by the author must be regarded as equivalent to an autograph manuscript". The lack of autograph manuscripts
applies to many cultures other than Greek and Roman. In such a situation, a key objective becomes the identification of the first exemplar before any split in
the tradition. That exemplar is known as the archetype. "If we succeed in establishing the text of [the archetype], the constitutio (reconstruction of the
original) is considerably advanced.
</item 42>

<item 43>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 43>

<item 44>
Christoph Froschauer
Christoph Froschauer (ca. 1490 – 1 April 1564) was the first printer in Zurich, notably for printing the Froschauer Bible, the Zwinglian Bible translation. His
workshop is the nucleus of the Orell Füssli publishing house.
</item 44>

<item 45>
The Final Testament of the Holy Bible
The Final Testament of the Holy Bible is a novel written by James Frey, published by Gagosian Gallery in 2011. The book is published in the UK by John Murray
with the shortened title "The Final Testament".
</item 45>

<item 46>
New International Version
The New International Version (NIV) is an English translation of the Bible first published in 1978 by Biblica (formerly the International Bible Society). The
NIV was published to meet the need for a modern translation done by Bible scholars using the earliest, highest quality manuscripts available. Of equal
importance was that the Bible be expressed in broadly understood modern English.
</item 46>

<item 47>
Bible translations into English
Partial Bible translations into languages of the English people can be traced back to the late 7th century, including translations into Old and Middle English.
More than 450 translations into English have been written.
</item 47>

<item 48>
Deuterocanonical books
The deuterocanonical books (from the Greek meaning ``belonging to the second canon '') is a term adopted in 16th century by the Roman Catholic Church to denote
those books and passages of the Christian Old Testament, as defined in 1546 by the Council of Trent, that were not found in the Hebrew Bible. The term
distinguished these texts both from those that were termed protocanonical books, which were the books of the Hebrew canon; and from the apocryphal books, which
were those books of Jewish origin that were known sometimes to have been read in church as scripture but which the Council considered not to be canonical.
</item 48>

<item 49>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 49>

<item 50>
Father of Frankenstein
Father of Frankenstein is a 1995 novel by Christopher Bram which speculates on the last days of the life of film director James Whale. Whale directed such
groundbreaking works as the 1931 "Frankenstein" and 1933's "The Invisible Man" and was a pioneer in the horror film genre.
</item 50>
=== END ITEM id=ad34f32de5681547 ===

=== ITEM id=6b8d7b0c16c3ca4f ===
Gold sentences and facts:
Sentence 0: Today the boundaries of the Ukrainian language to the Russian language are still not drawn clearly, with an intermediate dialect between them, called Surzhyk, developing in Ukraine.
  Fact 0.0: The boundaries of the Ukrainian language to the Russian language are still not drawn clearly today.
  Fact 0.1: An intermediate dialect between Ukrainian and Russian, called Surzhyk, is developing in Ukraine.
Sentence 1: In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the Soviet president.
  Fact 1.0: In mid-November, The Shevchenko Ukrainian Language Society was officially registered.
  Fact 1.1: On November 19, 1989, a public gathering in Kiev attracted thousands of mourners, friends and family.
  Fact 1.2: The November 19, 1989 gathering was for the reburial in Ukraine of three inmates of Gulag Camp No. 36 in Perm in the Ural Mountains.
  Fact 1.3: The three reburied inmates were human-rights activists Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn.
  Fact 1.4: Gulag Camp No. 36 in Perm was infamous.
  Fact 1.5: The remains of the three reburied inmates were reinterred in Baikove Cemetery.
  Fact 1.6: On November 26, 1989, a day of prayer and fasting was proclaimed by Cardinal Myroslav Lubachivsky.
  Fact 1.7: Thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II and Soviet President Gorbachev.
  Fact 1.8: On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic congregations to register as legal organizations.
  Fact 1.9: The decree was proclaimed on December 1.
  Fact 1.10: The proclamation of the decree coincided with a meeting at the Vatican between the pope and the Soviet president.
Sentence 2: In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras Shevchenko.
  Fact 2.0: In late February, large public rallies took place in Kiev to protest the election laws.
  Fact 2.1: The late February rallies took place on the eve of the March 26 elections to the USSR Congress of People's Deputies.
  Fact 2.2: The late February rallies called for the resignation of Volodymyr Scherbytsky, first secretary of the Communist Party of Ukraine.
  Fact 2.3: Volodymyr Scherbytsky was lampooned as 'the mastodon of stagnation.'
  Fact 2.4: The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev.
  Fact 2.5: On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv.
  Fact 2.6: The February 26, 1989 Lviv service marked the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras Shevchenko.

Retrieved items:
<item 1>
Oleg Petrovich Orlov
Oleg Petrovich Orlov (born April 4, 1953 in Moscow) is a biologist, participator in post-soviet human rights movements in Russia, chairman of the Board of Human
Rights Center “Memorial,” executive board member of the Center's International, Historic-Educational Society. From 2004-2006 was in the President of the Russian
Federation's council for the development of civil society and human rights institutions. Laureate of the “For Freedom of Thought” award, given in honor of
Andrei Sakharov (2009). Member of the federal political council movement “Solidarity.”
</item 1>

<item 2>
Dissolution of the Soviet Union
On September 30, 1989, thousands of Belorussians, denouncing local leaders, marched through Minsk to demand additional cleanup of the 1986 Chernobyl disaster
site in Ukraine. Up to 15,000 protesters wearing armbands bearing radioactivity symbols and carrying the banned red-and-white Belorussian national flag filed
through torrential rain in defiance of a ban by local authorities. Later, they gathered in the city center near the government's headquarters, where speakers
demanded resignation of Yefrem Sokolov, the republic's Communist Party leader, and called for the evacuation of half a million people from the contaminated
zones.
</item 2>

<item 3>
KVN
For more than 20 years TV broadcasts of KVN games receive the highest ratings in Russia. The popularity of the game is so high that even politicians use it as
an opportunity to gain extra points, Boris Yeltsin, Vladimir Putin and Dmitry Medvedev attended games played before the elections. The game of KVN helps in
interstate relationships. The CIS–Israel game broadcast on September 19, 1992 helped in warming up relationships between the two countries (mostly on Russia's
side). KVN became part of the culture, illustrated by the fact that it became a game of choice in Russian-speaking communities around the globe.
</item 3>

<item 4>
Russian language
Russian (ру́сский язы́к, russkiy yazyk, pronounced [ˈruskʲɪj jɪˈzɨk] ( listen)) is an East Slavic language and an official language in Russia, Belarus,
Kazakhstan, Kyrgyzstan and many minor or unrecognised territories. It is an unofficial but widely-spoken language in Ukraine, Latvia, Estonia, and to a lesser
extent, the other countries that were once constituent republics of the Soviet Union and former participants of the Eastern Bloc. Russian belongs to the family
of Indo-European languages and is one of the three living members of the East Slavic languages. Written examples of Old East Slavonic are attested from the 10th
century onwards.
</item 4>

<item 5>
Anatoly Chubais
Anatoly Borisovich Chubais (; born 16 June 1955) is a Russian politician and businessman of Russian and Jewish origin who was responsible for privatization in
Russia as an influential member of Boris Yeltsin's administration in the early 1990s. During this period, he was a key figure in introducing market economy and
the principles of private ownership to Russia after the fall of the Soviet Union.
</item 5>

<item 6>
Yosyf Zisels
He was a member of the Ukrainian Helsinki group (UHG), involved in the samizdat movement, human rights activist, prominent activist in the Jewish movement in
Ukraine, and a political prisoner.
</item 6>

<item 7>
Russian Soviet Federative Socialist Republic
The Russian SFSR was controlled by the Communist Party of the Soviet Union, until the abortive 1991 August coup, which prompted President Yeltsin to suspend the
recently created Communist Party of the Russian Soviet Federative Socialist Republic.
</item 7>

<item 8>
Alek Rapoport
Alek Rapoport (November 24, 1933, Kharkiv, Ukraine SSR – February 4, 1997, San Francisco) was a Russian Nonconformist artist, art theorist and teacher.
</item 8>

<item 9>
Leonid Brezhnev
Leonid Ilyich Brezhnev (; Russian: Леони́д Ильи́ч Бре́жнев, IPA: [lʲɪɐˈnʲid ɪˈlʲjidʑ ˈbrʲeʐnʲɪf] (listen); Ukrainian: Леоні́д Іллі́ч Бре́жнєв, 19 December 1906
(O.S. 6 December) – 10 November 1982) was a Soviet politician. The fifth leader of the Soviet Union, he was General Secretary of the Central Committee of the
governing Communist Party of the Soviet Union (CPSU) from 1964 until his death in 1982. Ideologically, he was a Marxist-Leninist. He presided over the Soviet
Union's greatest involvement in world affairs, including détente with the West. But he also increasingly confronted the Sino-Soviet split, which divided and
weakened communist parties across the world.
</item 9>

<item 10>
Nikita Belykh
Nikita Belykh was born on June 13, 1975. He graduated from Perm State University. In 1998 he became vice president of the Perm Financial-Industrial Group. In
2001 Belykh was first elected to the Legislative Assembly of the Perm Oblast, where he became chairman of the committee on economic policy and taxation.
</item 10>

<item 11>
Leonid Brezhnev
In domestic affairs, he presided over a steady decline in morale, marked by corruption, inefficiency, and rapidly widening weakness in technological advances,
especially computers. Nevertheless he was a force for political stability inside the Kremlin, maintaining his power despite his rapidly declining health after
1975.
</item 11>

<item 12>
Dissolution of the Soviet Union
This liberalization, however, fostered nationalist movements and ethnic disputes within the Soviet Union. It also led indirectly to the revolutions of 1989, in
which Soviet-imposed communist regimes of the Warsaw Pact were peacefully toppled (Romania excepted), which in turn increased pressure on Gorbachev to introduce
greater democracy and autonomy for the Soviet Union's constituent republics. Under Gorbachev's leadership, the Communist Party of the Soviet Union in 1989
introduced limited competitive elections to a new central legislature, the Congress of People's Deputies (although the ban on other political parties was not
lifted until 1990).
</item 12>

<item 13>
Slavko Šurdonja
Slavko Šurdonja (1 October 1912 in Sušak – 8 January 1943 in Belgrade) was a Croatian, Yugoslav international, football player.
</item 13>

<item 14>
Russia
Judiciary: The Constitutional Court, Supreme Court and lower federal courts, whose judges are appointed by the Federation Council on the recommendation of the
President, interpret laws and can overturn laws they deem unconstitutional.The president is elected by popular vote for a six-year term (eligible for a second
term, but not for a third consecutive term). Ministries of the government are composed of the Premier and his deputies, ministers, and selected other
individuals; all are appointed by the President on the recommendation of the Prime Minister (whereas the appointment of the latter requires the consent of the
State Duma). Leading political parties in Russia include United Russia, the Communist Party, the Liberal Democratic Party, and A Just Russia. In 2017, Russia
was ranked as 135th of 167 countries in the Democracy Index, compiled by The Economist Intelligence Unit, while the World Justice Project, as of 2014, ranked
Russia 80th of 99 countries surveyed in terms of rule of law.
</item 14>

<item 15>
Dissolution of the Soviet Union
In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's
Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of
stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people
participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras
Shevchenko.
</item 15>

<item 16>
Dialect
Today the boundaries of the Ukrainian language to the Russian language are still not drawn clearly, with an intermediate dialect between them, called Surzhyk,
developing in Ukraine.
</item 16>

<item 17>
Dissolution of the Soviet Union
On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian
tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber
of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law,
and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since
December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the
Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by
Russia ceased operation, and individual republics assumed the central government's role.
</item 17>

<item 18>
Vitaliy Kononov
Vitaly Mykolayovych Kononov (; born 2 April 1950 in Kobuleti, Adjara) was a candidate in the 2004 Ukrainian presidential election, nominated by the Green Party
of Ukraine, which he then chaired. He was a national deputy of Ukraine, and been concerned with issues such as youth politics, physical training and sport.
Since 1999, he has been a member of the Board of Ukrainian-wide union of democratic forces "Consent". He was also a presidential candidate in 1999, receiving
0.29% of the votes and finished 11th of 13 candidates.
</item 18>

<item 19>
Yakov Chubin
Yakov Chubin also known as Yakov Shub (Mstsislaw, Mogilyov Governorate, 1893 – Moscow, November 1956) served as the seventh General Secretary of the Communist
Party of the Turkmen SSR.
</item 19>

<item 20>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 20>
=== END ITEM id=6b8d7b0c16c3ca4f ===

=== ITEM id=88d880ef01c484d0 ===
Gold sentences and facts:
Sentence 0: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 0.0: Martin Luther made harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 0.1: Theologians appear to agree that Martin Luther adhered to the Marian decrees of the ecumenical councils.
  Fact 0.2: Theologians appear to agree that Martin Luther adhered to the dogmas of the church.
  Fact 0.3: Martin Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 0.4: Martin Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 0.5: Special attention is given to the assertion that Martin Luther was a firm adherent of the Immaculate Conception view.
  Fact 0.6: Martin Luther was a firm adherent of the Immaculate Conception view some three hundred years before its dogmatization.
  Fact 0.7: The Immaculate Conception was dogmatized by Pope Pius IX in 1854.
  Fact 0.8: Others maintain that Martin Luther in later years changed his position on the Immaculate Conception.
  Fact 0.9: The Immaculate Conception was undefined in the Church at that time.
  Fact 0.10: Martin Luther maintained the sinlessness of Mary throughout her life.
  Fact 0.11: Early in his life, for Martin Luther the Assumption of Mary was an understood fact.
  Fact 0.12: Martin Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 0.13: Martin Luther stopped celebrating the feast of the Assumption.
  Fact 0.14: Martin Luther believed that Mary and the saints live on after death.
  Fact 0.15: Throughout his career as a priest-professor-reformer, Martin Luther preached about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 0.16: Martin Luther argued about the veneration of Mary throughout his career.
  Fact 0.17: Martin Luther taught about the veneration of Mary throughout his career.
  Fact 0.18: Martin Luther's views on Mary are intimately linked to his Christocentric theology.
  Fact 0.19: Martin Luther's views on Mary have consequences for liturgy and piety.
  Fact 0.20: Martin Luther revered Mary.
  Fact 0.21: Martin Luther criticized the "Papists" for blurring the line between high admiration of the grace of God in a human being and religious service given to another creature.
  Fact 0.22: Martin Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 0.23: Martin Luther considered the Roman Catholic practice of making intercessory requests to Mary and other departed saints to be idolatry.
  Fact 0.24: Martin Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 0.25: The sermon was preached at Wittenberg only a month before Martin Luther's death.
Sentence 1: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 1.0: There had been significant earlier attempts to reform the Catholic Church before Luther.
  Fact 1.1: Jan Hus, Peter Waldo, and John Wycliffe made earlier attempts to reform the Catholic Church.
  Fact 1.2: Martin Luther is widely acknowledged to have started the Reformation.
  Fact 1.3: Martin Luther started the Reformation with the Ninety-five Theses.
  Fact 1.4: Martin Luther began by criticising the sale of indulgences.
  Fact 1.5: Martin Luther insisted that the Pope had no authority over purgatory.
  Fact 1.6: Martin Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 1.7: The Protestant Reformation came to incorporate doctrinal changes such as complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 1.8: The Protestant Reformation came to incorporate the belief that faith in Jesus, not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 1.9: The core motivation behind the Reformation's doctrinal changes was theological.
  Fact 1.10: Many other factors played a part in the Reformation.
  Fact 1.11: The rise of nationalism was a factor in the Reformation.
  Fact 1.12: The Western Schism eroded loyalty to the Papacy.
  Fact 1.13: The perceived corruption of the Roman Curia was a factor in the Reformation.
  Fact 1.14: The impact of humanism was a factor in the Reformation.
  Fact 1.15: The new learning of the Renaissance questioned much traditional thought.
Sentence 2: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 2.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 2.1: Anhalt-Bitterfeld is a neighboring district of Wittenberg.
  Fact 2.2: Dessau-Roßlau is a neighboring district-free city of Wittenberg.
  Fact 2.3: Potsdam-Mittelmark is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.4: Teltow-Fläming is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.5: Elbe-Elster is a neighboring district of Wittenberg in Brandenburg.
  Fact 2.6: Nordsachsen is a neighboring district of Wittenberg in the Free State of Saxony.
  Fact 2.7: The neighboring districts are listed clockwise from the west.
Sentence 3: The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
  Fact 3.0: Bernhard Lichtenberg lived from 3 December 1875 to 5 November 1943.
  Fact 3.1: Bernhard Lichtenberg was a German Roman Catholic priest.
  Fact 3.2: Bernhard Lichtenberg was a German Roman Catholic theologian.
  Fact 3.3: Bernhard Lichtenberg died while in the custody of forces of the Third Reich.
  Fact 3.4: Bernhard Lichtenberg has been awarded the title of Righteous among the Nations.
  Fact 3.5: Bernhard Lichtenberg has been beatified by the Catholic Church.

Retrieved items:
<item 1>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 1>

<item 2>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 2>

<item 3>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 3>

<item 4>
Mechtilde of the Blessed Sacrament
Mechtilde of the Blessed Sacrament (birth name Catherine de Bar, 31 December 1614 – 6 April 1698), was born at Saint-Dié, Lorraine in northeastern France.
</item 4>

<item 5>
Beringer's Lying Stones
Beringer's Lying Stones ("Lügensteine") are pieces of limestone carved into the shape of various animals, discovered in 1725 by Professor Johann Bartholomeus
Adam Beringer, Dean of the Faculty of Medicine at the University of Würzburg. Beringer believed them to be fossils, and because some of them also bore the name
of God in Hebrew, suggested that they might be of divine origin. In fact, he was the victim of a hoax, perpetrated on him by his colleagues ex-Jesuit J. Ignatz
Roderick, Professor of Geography and Mathematics, and Johann Georg von Eckhart, privy counselor and university librarian. Upon discovering the truth, Beringer
took his hoaxers to court, and the scandal that followed left all three of them in disgrace.
</item 5>

<item 6>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 6>

<item 7>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 7>

<item 8>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 8>

<item 9>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 9>

<item 10>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 10>

<item 11>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 11>

<item 12>
Marc H. Ellis
Marc H. Ellis (born 1952) is an American author, liberation theologian, and a retired University Professor of Jewish Studies, Professor of History and Director
of the Center for Jewish Studies at Baylor University. He is currently visiting professor of several international universities, including the University of
Innsbruck, Austria and the United Nations University for Peace, Costa Rica.
</item 12>

<item 13>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 13>

<item 14>
André Lichtenberger
André Lichtenberger (29 November 1870, Strasbourg – 23 March 1940, Paris) was a French novelist and sociologist. He held a Doctor of Letters in history. He was
the son of theologian Frédéric Auguste Lichtenberger.
</item 14>

<item 15>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 15>

<item 16>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 16>

<item 17>
Lisberg
Lisberg is a community in Bavaria, Germany. It is in the Upper Franconian district of Bamberg and a member of the administrative community
("Verwaltungsgemeinschaft") of Lisberg, lying in the Steigerwald (forest).
</item 17>

<item 18>
Mariánská Týnice
Mariánská Týnice is a former pilgrimage destination in Bohemia, now the Czech Republic, with the Baroque Church of the Annunciation and the Cistercian Provost
Office built by Jan Santini Aichel in the 18th century.
</item 18>

<item 19>
Brendlorenzen
Brendlorenzen is a suburb of the town of Bad Neustadt an der Saale in the district of Unterfranken in Bavaria, Germany. The village is stretching along a single
main street for more than two kilometers. Its length is due to the growing together of originally two separate villages called Brend and Lorenzen. The latter
name is derived from the chapel of the same name, which is dedicated to Saint Lawrence (Lorenzo). Brend comes from the tributary of the same name, in whose
valley the place is located. Brendlorenzen has approximately 4500 residents with several new housing development sites spreading onto the surrounding farm land.
</item 19>

<item 20>
Battle of Höchst
The Battle of Höchst (20 June 1622) was fought between a combined Catholic League army led by Johan Tzerclaes, Count of Tilly and Gonzalo Fernández de Córdoba
and a Protestant army commanded by Christian the Younger, Duke of Brunswick-Lüneburg, close to the town of Höchst, today a suburb of the city of Frankfurt am
Main. The result was a one-sided Catholic League victory. . The action occurred during the Thirty Years' War.
</item 20>
=== END ITEM id=88d880ef01c484d0 ===
