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

=== ITEM id=46f4a2084dfd7e06 ===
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
Joseph Fort Newton
He was born in Decatur, Texas, the son of a Baptist minister turned attorney. He attended Southern Baptist Seminary, and Harvard University. While at Harvard he
studied under William James. Newton held the honorary degrees of Doctor of Hebrew Literature (Coe College, 1912), Doctor of Divinity (Tufts University, 1919),
Doctor of Humane Letters (Hobart and William Smith Colleges, 1926), and Doctor of Laws (Temple University, 1929).
</item 1>

<item 2>
Spiritual Exercises of Ignatius of Loyola
The Spiritual Exercises of Ignatius of Loyola (Latin original: "Exercitia spiritualia"), composed 1522–1524, are a set of Christian meditations, contemplations,
and prayers written by Saint Ignatius of Loyola, a 16th-century Spanish priest, theologian, and founder of the Society of Jesus (Jesuits). Divided into four
thematic "weeks" of variable length, they are designed to be carried out over a period of 28 to 30 days. They were composed with the intention of helping
participants in religious retreats to discern the will of God in their lives, leading to a personal commitment to follow Jesus whatever the cost. Their
underlying theology has been found agreeable to other Christian denominations who make use of them and also for addressing problems facing society in the 21st
century.
</item 2>

<item 3>
Johannes Schüssler
The first edition of any of the works of Josephus consists of the fourth-century Latin translation of The Jewish War ascribed to Rufinus, and the sixth-century
translation of the Jewish Antiquities made at the behest of Cassiodorus. Printed only 14 years after Gutenberg's Bible, it is the first dated book of the
printer J. Schüssler in Augsburg.
</item 3>

<item 4>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 4>

<item 5>
Muslim world
Yet another influential philosopher who had an influence on modern philosophy was Ibn Tufail. His philosophical novel, Hayy ibn Yaqdha, translated into Latin as
Philosophus Autodidactus in 1671, developed the themes of empiricism, tabula rasa, nature versus nurture, condition of possibility, materialism, and Molyneux's
problem. European scholars and writers influenced by this novel include John Locke, Gottfried Leibniz, Melchisédech Thévenot, John Wallis, Christiaan Huygens,
George Keith, Robert Barclay, the Quakers, and Samuel Hartlib.
</item 5>

<item 6>
Thomas S. Hinde
Thomas Spottswood Hinde (April 19, 1785 – February 9, 1846) was an American newspaper editor, opponent of slavery, author, historian, real estate investor,
Methodist minister and a founder of the city of Mount Carmel, Illinois. Members of the Hinde family were prominent in Virginia, Kentucky, Ohio, and Illinois.
His sons Charles T. Hinde became a shipping magnate and Edmund C. Hinde an adventurer. He was the father-in-law of judge Charles H. Constable.
</item 6>

<item 7>
Protestantism
As the Reformers wanted all members of the church to be able to read the Bible, education on all levels got a strong boost. By the middle of the eighteenth
century, the literacy rate in England was about 60 per cent, in Scotland 65 per cent, and in Sweden eight of ten men and women were able to read and to write.
Colleges and universities were founded. For example, the Puritans who established Massachusetts Bay Colony in 1628 founded Harvard College only eight years
later. About a dozen other colleges followed in the 18th century, including Yale (1701). Pennsylvania also became a centre of learning.
</item 7>

<item 8>
Brite Divinity School
Brite Divinity School is affiliated with and located at Texas Christian University. It is also affiliated with the Christian Church (Disciples of Christ). Along
with being accredited by the Christian Church (Disciples of Christ), Brite is approved by the University Senate of the United Methodist Church and receives
support for its Baptist Studies program from the Cooperative Baptist Fellowship. About thirty different denominations are represented in the student body of
Brite, with the largest two usually being members of the Disciples of Christ and the United Methodist Churches. The current 20 full-time faculty members
represent several different denominations.
</item 8>

<item 9>
Ralph de Toledano
Ralph de Toledano (1916–2007) was a 20th-century American writer in the conservative movement in the United States throughout the second half of the 20th
century. A friend of Richard Nixon, he was a journalist and editor of "Newsweek" and the "National Review", and the author of 26 books, including two novels and
a book of poetry. Besides his political contributions, he also wrote about music, particularly jazz.
</item 9>

<item 10>
The Four and Twenty Elders Casting their Crowns before the Divine Throne
The Four and Twenty Elders Casting their Crowns before the Divine Throne is a pencil drawing and watercolour on paper by the English poet, painter and
printmaker William Blake. Created circa 1803–1805, the drawing has been held in London's Tate gallery since 1949. It is likely a visionary and hallucinatory
summary of scenes from Chapters 4 and 5 of the Book of Revelation when the throne of God was presented to the prophet Saint John the Divine.
</item 10>

<item 11>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 11>

<item 12>
David Markson
David Merrill Markson (December 20, 1927 – c. June 4, 2010) was an American novelist. He was the author of several postmodern novels, including "Springer's
Progress", "Wittgenstein's Mistress", and "Reader's Block". His final book, "The Last Novel", published in 2007, was called "a real tour de force" by "The New
York Times".
</item 12>

<item 13>
Codex Alexandrinus
The Codex Alexandrinus (London, British Library, MS Royal 1. D. V-VIII; Gregory-Aland no. A or 02, Soden δ 4) is a fifth-century manuscript of the Greek Bible,
containing the majority of the Septuagint and the New Testament. It is one of the four Great uncial codices. Along with the Codex Sinaiticus and the Vaticanus,
it is one of the earliest and most complete manuscripts of the Bible. Brian Walton assigned Alexandrinus the capital Latin letter A in the Polyglot Bible of
1657. This designation was maintained when the system was standardized by Wettstein in 1751. Thus, Alexandrinus held the first position in the manuscript list.
</item 13>

<item 14>
Westminster Abbey
Until the 19th century, Westminster was the third seat of learning in England, after Oxford and Cambridge. It was here that the first third of the King James
Bible Old Testament and the last half of the New Testament were translated. The New English Bible was also put together here in the 20th century. Westminster
suffered minor damage during the Blitz on 15 November 1940.
</item 14>

<item 15>
The Message (Bible)
The Message: The Bible in Contemporary Language was created and translated by Eugene H. Peterson and published in segments from 1993 to 2002. It is an idiomatic
translation of the original languages of the Bible. The Message was translated by Peterson from the original languages. It is a highly idiomatic translation,
using contemporary slang from the US rather than a more neutral International English, and it falls on the extreme dynamic end of the dynamic and formal
equivalence spectrum.
</item 15>

<item 16>
Petrus Ramus
Petrus Ramus (; Anglicized to Peter Ramus ; 1515 – 26 August 1572) was an influential French humanist, logician, and educational reformer. A Protestant convert,
he was one of the most prominent victims of the St. Bartholomew's Day massacre.
</item 16>

<item 17>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 17>

<item 18>
Sunday Mercury (New York)
The Sunday Mercury (1839–1896) (sometimes referred to as the New York Sunday Mercury) was a weekly Sunday newspaper published in New York City that grew to
become the highest-circulation weekly newspaper (at least by its own claims) in the United States at its peak. It was known for publishing and popularizing the
work of many notable 19th-century writers, including Charles Farrar Browne and Robert Henry Newell, and was the first Eastern paper to publish Mark Twain. It
was also the first newspaper to provide regular coverage of baseball, and was popular for the extensive war correspondence from soldiers it published during the
Civil War.
</item 18>

<item 19>
Harvard University
Harvard was formed in 1636 by vote of the Great and General Court of the Massachusetts Bay Colony. It was initially called "New College" or "the college at New
Towne". In 1638, the college became home for North America's first known printing press, carried by the ship John of London. In 1639, the college was renamed
Harvard College after deceased clergyman John Harvard, who was an alumnus of the University of Cambridge. He had left the school £779 and his library of some
400 books. The charter creating the Harvard Corporation was granted in 1650.
</item 19>

<item 20>
King James Version
It was first printed by Robert Barker, the King's Printer, and was the third translation into English approved by the English Church authorities: The first had
been the Great Bible, commissioned in the reign of King Henry VIII (1535), and the second had been the Bishops' Bible, commissioned in the reign of Queen
Elizabeth I (1568). In January 1604, King James I convened the Hampton Court Conference, where a new English version was conceived in response to the problems
of the earlier translations perceived by the Puritans, a faction of the Church of England. The translation is noted for its ``majesty of style '', and has been
described as one of the most important books in English culture and a driving force in the shaping of the English - speaking world.
</item 20>

<item 21>
Bible translations into English
The first complete Roman Catholic Bible in English was the Douay -- Rheims Bible, of which the New Testament portion was published in Rheims in 1582 and the Old
Testament somewhat later in Douay in Gallicant Flanders. The Old Testament was completed by the time the New Testament was published, but due to extenuating
circumstances and financial issues was not published until nearly three decades later, in two editions, the first released in 1609, and the rest of the OT in
1610. In this version, the seven deuterocanonical books are mingled with the other books, rather than kept separate in an appendix.
</item 21>

<item 22>
Textual criticism
Maas comments further that "A dictation revised by the author must be regarded as equivalent to an autograph manuscript". The lack of autograph manuscripts
applies to many cultures other than Greek and Roman. In such a situation, a key objective becomes the identification of the first exemplar before any split in
the tradition. That exemplar is known as the archetype. "If we succeed in establishing the text of [the archetype], the constitutio (reconstruction of the
original) is considerably advanced.
</item 22>

<item 23>
Translation
One of the first recorded instances of translation in the West was the rendering of the Old Testament into Greek in the 3rd century BCE. The translation is
known as the "Septuagint", a name that refers to the seventy translators (seventy-two, in some versions) who were commissioned to translate the Bible at
Alexandria, Egypt. Each translator worked in solitary confinement in his own cell, and according to legend all seventy versions proved identical. The Septuagint
became the source text for later translations into many languages, including Latin, Coptic, Armenian and Georgian.
</item 23>

<item 24>
Joseph Smith
Joseph Smith Jr. (December 23, 1805 -- June 27, 1844) was an American religious leader and founder of Mormonism and the Latter Day Saint movement. When he was
twenty - four, Smith published the Book of Mormon. By the time of his death fourteen years later, he had attracted tens of thousands of followers and founded a
religious culture that continues to the present.
</item 24>

<item 25>
The Message (Bible)
The Message: The Bible in Contemporary Language was created by Eugene H. Peterson and published in segments from 1993 to 2002. It is an idiomatic translation of
the original languages of the Bible. The Message was translated by Peterson from the original languages. It is a highly idiomatic translation, using
contemporary slang from the US rather than a more neutral International English, and it falls on the extreme dynamic end of the dynamic and formal equivalence
spectrum.
</item 25>

<item 26>
Deuterocanonical books
The deuterocanonical books (from the Greek meaning ``belonging to the second canon '') is a term adopted in 16th century by the Roman Catholic Church to denote
those books and passages of the Christian Old Testament, as defined in 1546 by the Council of Trent, that were not found in the Hebrew Bible. The term
distinguished these texts both from those that were termed protocanonical books, which were the books of the Hebrew canon; and from the apocryphal books, which
were those books of Jewish origin that were known sometimes to have been read in church as scripture but which the Council considered not to be canonical.
</item 26>

<item 27>
Protestantism
The use of the phrases as summaries of teaching emerged over time during the Reformation, based on the overarching principle of sola scriptura (by scripture
alone). This idea contains the four main doctrines on the Bible: that its teaching is needed for salvation (necessity); that all the doctrine necessary for
salvation comes from the Bible alone (sufficiency); that everything taught in the Bible is correct (inerrancy); and that, by the Holy Spirit overcoming sin,
believers may read and understand truth from the Bible itself, though understanding is difficult, so the means used to guide individual believers to the true
teaching is often mutual discussion within the church (clarity).
</item 27>

<item 28>
Jehovah's Witnesses
Jehovah's Witnesses believe their religion is a restoration of first-century Christianity. Doctrines of Jehovah's Witnesses are established by the Governing
Body, which assumes responsibility for interpreting and applying scripture. The Governing Body does not issue any single, comprehensive "statement of faith",
but prefers to express its doctrinal position in a variety of ways through publications published by the Watch Tower Society. Their publications teach that
doctrinal changes and refinements result from a process of progressive revelation, in which God gradually reveals his will and purpose, and that such
enlightenment or "new light" results from the application of reason and study, the guidance of the holy spirit, and direction from Jesus Christ and angels. The
Society also teaches that members of the Governing Body are helped by the holy spirit to discern "deep truths", which are then considered by the entire
Governing Body before it makes doctrinal decisions. The religion's leadership, while disclaiming divine inspiration and infallibility, is said to provide
"divine guidance" through its teachings described as "based on God's Word thus ... not from men, but from Jehovah."
</item 28>

<item 29>
Journal of Theoretical Biology
The journal was established in 1961. Its founding editor-in-chief was English biologist James F. Danielli, who remained editor until his death in 1984. Other
notable founding members of the Editorial Board included Melvin Calvin, Barry Commoner, Christian De Duve, Daniel Mazia, Jacques Monod, Conrad Waddington, and
John Zachary Young. The "Journal of Theoretical Biology" is published by Elsevier and, , the editors-in-chief are Denise Kirschner (University of Michigan
Medical School), Yoh Iwasa (Kyushu University), and Lewis Wolpert (University College London). According to the "Journal Citation Reports", the journal has a
2015 impact factor of 2.049.
</item 29>

<item 30>
Brothers of Christian Instruction
The Brothers of Christian Instruction (, F.I.C.P.), commonly known as the La Mennais Brothers, is a Catholic educational organization founded in 1819 by Gabriel
Deshayes and Jean-Marie de la Mennais for the instruction of youth. Their aim remains that of their Founder: "to educate the young and to make Jesus Christ
better known and better loved".
</item 30>

<item 31>
The Book of Bond
The Book of Bond or, Every Man His Own 007 is a book by Kingsley Amis which was first published by Jonathan Cape in 1965. For this work, Amis used the pseudonym
Lt.-Col. William ("Bill") Tanner. In Ian Fleming's James Bond novels, Bill Tanner is M's chief of staff and a recurring character throughout the series.
</item 31>

<item 32>
Texar's Revenge, or, North Against South
Texar's Revenge, or, North Against South () is the full title of the English translation of the novel written by the French science-fiction author Jules Verne,
and centers on the story of James Burbank, an antislavery northerner living near Jacksonville, Florida, and Texar, a pro-slavery southerner who holds a vendetta
against Burbank. Originally published in France in 1887, the book received a tepid reaction upon its release in the United States, partly because of Verne's
inexpertise regarding some details of the American Civil War, and has since fallen into obscurity compared to many of Verne's other works.
</item 32>

<item 33>
King James Version
The King James Version (KJV), also known as the King James Bible (KJB) or simply the Authorized Version (AV), is an English translation of the Christian Bible
for the Church of England, begun in 1604 and completed / published in 1611. The books of the King James Version include the 39 books of the Old Testament, an
intertestamental section containing 14 books of the Apocrypha, and the 27 books of the New Testament.
</item 33>

<item 34>
777 (number)
Christian denominations consider seven to be a holy number because Genesis says that God rested on the 7th day and man was created on the 6th day. Because God
rested on the 7th day, that is the reason for the observance of the Hebrew Sabbath on the last day of the week. The 7th day of the week is indicated on the
Hebrew Lunar calendar containing 13 months of four weeks each. According to the American publication, the Orthodox Study Bible, 777 represents the threefold
perfection of the Trinity. The number 777, as triple 7, can be contrasted against triple 6, for the Number of the Beast as 666 (rather than variant 616).
</item 34>

<item 35>
Pope Paul VI
In December 2013, Vatican officials approved a supposed miracle that was attributed to the intercession of the late pontiff which was the curing of an unborn
child in California, U.S.A in the 1990s. It was expected that Pope Francis would approve the miracle in the near future, thus, warranting the beatification of
the late pontiff. In February 2014, it was reported that the consulting Vatican theologians to the Congregation for the Causes of Saints recognized the miracle
attributed to the late pontiff.
</item 35>

<item 36>
Bible translations into Greek
The first known translation of the Bible into Greek is called the Septuagint (LXX; 3rd -- 1st centuries BC). The LXX was written in Koine Greek. It contains the
Hebrew Bible translated from Hebrew and Aramaic. It also includes several other documents which are considered to have differing levels of authority by various
Christian churches. Some of these other documents are believed to have been written originally in Greek.
</item 36>

<item 37>
Russian Synodal Bible
The Russian Synodal Bible (Russian: Синодальный перевод, The Synodal Translation) is a Russian non-Church Slavonic translation of the Bible commonly used by the
Russian Orthodox Church, Russian Baptists and other Protestant as well as Roman Catholic communities in Russia.
</item 37>

<item 38>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 38>

<item 39>
Biblical apocrypha
Although the term apocrypha had been in use since the 5th century, it was in Luther's Bible of 1534 that the Apocrypha was first published as a separate
intertestamental section. To this date, the Apocrypha is ``included in the lectionaries of Anglican and Lutheran Churches. ''Moreover, the Revised Common
Lectionary, in use by most mainline Protestants including Methodists and Moravians, lists readings from the Apocrypha in the liturgical kalendar, although
alternate Old Testament scripture lessons are provided.
</item 39>

<item 40>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 40>

<item 41>
Bible translations into Greek
The New Testament part of the Christian Bible was originally written in Koine Greek, as most of the Church and scholars believe, and is therefore not a
translation (notwithstanding that some reference material may have been from Aramaic). However, like other living languages, the Greek language has developed
over time. Therefore, various translations have been completed over the centuries to make it easier for Greek speakers to understand Holy Scripture.
Translations of the Old Testament, which is the other part of the Christian Bible, have been completed for similar reasons.
</item 41>

<item 42>
William W. Blair
Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint
movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
</item 42>

<item 43>
Marc H. Ellis
Marc H. Ellis (born 1952) is an American author, liberation theologian, and a retired University Professor of Jewish Studies, Professor of History and Director
of the Center for Jewish Studies at Baylor University. He is currently visiting professor of several international universities, including the University of
Innsbruck, Austria and the United Nations University for Peace, Costa Rica.
</item 43>

<item 44>
Mayflower Compact
In the name of God, Amen. We, whose names are underwritten, the loyal subjects of our dread Sovereign Lord King James, by the Grace of God, of Great Britain,
France, and Ireland, King, defender of the Faith, etc.
</item 44>

<item 45>
Barnabas
Although the date, place, and circumstances of his death are historically unverifiable, Christian tradition holds that Barnabas was martyred at Salamis, Cyprus,
in 61 AD. He is traditionally identified as the founder of the Cypriot Orthodox Church. The feast day of Barnabas is celebrated on June 11.
</item 45>

<item 46>
Pope Paul VI
Paul VI supported the new-found harmony and cooperation with Protestants on so many levels. When Cardinal Augustin Bea went to see him for permission for a
joint Catholic-Protestant translation of the Bible with Protestant Bible societies, the pope walked towards him and exclaimed, "as far as the cooperation with
Bible societies is concerned, I am totally in favour." He issued a formal approval on Pentecost 1967, the feast on which the Holy Spirit descended on the
Christians, overcoming all linguistic difficulties, according to Christian tradition.
</item 46>

<item 47>
Fire and brimstone
Fire and brimstone (or, alternatively, brimstone and fire) is an idiomatic expression of referring to God's wrath in the Hebrew Bible (Old Testament) and the
New Testament. In the Bible, it often appears in reference to the fate of the unfaithful. Brimstone, an archaic term synonymous with sulfur, evokes the acrid
odor of sulphur dioxide given off by lightning strikes. Lightning was understood as divine punishment by many ancient religions; the association of sulphur with
God's retribution is common in the Bible. The English phrase ``fire and brimstone ''originates in the King James Bible.
</item 47>

<item 48>
Heresy
Constantine the Great, who along with Licinius had decreed toleration of Christianity in the Roman Empire by what is commonly called the "Edict of Milan", and
was the first Roman Emperor baptized, set precedents for later policy. By Roman law the Emperor was Pontifex Maximus, the high priest of the College of Pontiffs
(Collegium Pontificum) of all recognized religions in ancient Rome. To put an end to the doctrinal debate initiated by Arius, Constantine called the first of
what would afterwards be called the ecumenical councils and then enforced orthodoxy by Imperial authority.
</item 48>

<item 49>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 49>

<item 50>
New International Version
The New International Version (NIV) is an English translation of the Bible first published in 1978 by Biblica (formerly the International Bible Society). The
NIV was published to meet the need for a modern translation done by Bible scholars using the earliest, highest quality manuscripts available. Of equal
importance was that the Bible be expressed in broadly understood modern English.
</item 50>

<item 51>
Anno Domini
This calendar era is based on the traditionally reckoned year of the conception or birth of Jesus of Nazareth, with AD counting years from the start of this
epoch, and BC denoting years before the start of the era. There is no year zero in this scheme, so the year AD 1 immediately follows the year 1 BC. This dating
system was devised in 525 by Dionysius Exiguus of Scythia Minor, but was not widely used until after 800.
</item 51>

<item 52>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 52>

<item 53>
Jakob Rem
Jakob Rem (June 1546 - 12 October 1618) was an Austrian member of the Society of Jesus, a Catholic evangelical organization, and an early member of the
Congregation of Marian Fathers. He introduced the phrase "Mater admirablis" into the litany.
</item 53>

<item 54>
Rajyasamacharam
Rajyasamacharam Editor Dr. Herman Gundert First issue June 1847 Final issue December 1850 Company Basal Evangelical Mission society (BMS) Country India Based in
Illikkunnu
</item 54>

<item 55>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 55>

<item 56>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 56>

<item 57>
Middle Ages
The ecclesiastical structure of the Roman Empire survived the movements and invasions in the west mostly intact, but the papacy was little regarded, and few of
the western bishops looked to the bishop of Rome for religious or political leadership. Many of the popes prior to 750 were more concerned with Byzantine
affairs and eastern theological controversies. The register, or archived copies of the letters, of Pope Gregory the Great (pope 590–604) survived, and of those
more than 850 letters, the vast majority were concerned with affairs in Italy or Constantinople. The only part of Western Europe where the papacy had influence
was Britain, where Gregory had sent the Gregorian mission in 597 to convert the Anglo-Saxons to Christianity. Irish missionaries were most active in Western
Europe between the 5th and the 7th centuries, going first to England and Scotland and then on to the continent. Under such monks as Columba (d. 597) and
Columbanus (d. 615), they founded monasteries, taught in Latin and Greek, and authored secular and religious works.
</item 57>

<item 58>
Perkins Brailler
The original Perkins Brailler was produced in 1951 by David Abraham (1896–1978), a woodworking teacher at the Perkins School for the Blind that was dissatisfied
with problems of the existing technology. The director of the Perkins School for the Blind, Gabriel Farrell, asked Abraham to create an inexpensive and reliable
machine to allow students to more easily write braille. Farrell and Abraham worked with Edward Waterhouse, who was a math teacher at Perkins, to create the
design for the Brailler.
</item 58>

<item 59>
King James Version
In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals
were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
</item 59>

<item 60>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 60>

<item 61>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 61>

<item 62>
Father of Frankenstein
Father of Frankenstein is a 1995 novel by Christopher Bram which speculates on the last days of the life of film director James Whale. Whale directed such
groundbreaking works as the 1931 "Frankenstein" and 1933's "The Invisible Man" and was a pioneer in the horror film genre.
</item 62>

<item 63>
Federalism
Some Christians argue that the earliest source of political federalism (or federalism in human institutions; in contrast to theological federalism) is the
ecclesiastical federalism found in the Bible. They point to the structure of the early Christian Church as described (and prescribed, as believed by many) in
the New Testament. In their arguments, this is particularly demonstrated in the Council of Jerusalem, described in Acts chapter 15, where the Apostles and
elders gathered together to govern the Church; the Apostles being representatives of the universal Church, and elders being such for the local church. To this
day, elements of federalism can be found in almost every Christian denomination, some more than others.
</item 63>

<item 64>
James Kleist
Kleist joined with Joseph Lilly, C.M., to produce a more modern English translation of the Bible than the Douai Bible then in common usage among Catholics.
Under their editorship the work was laid to produce to the "Kleist-Lilly" translation, published posthumously in 1954, although work was completed by Christmas
1948. It never gained widespread acceptance, though, and was later totally supplanted by the translations produced by the Confraternity of Christian Doctrine,
which culminated in the publication of the New American Bible in 1970.
</item 64>

<item 65>
Christoph Froschauer
Christoph Froschauer (ca. 1490 – 1 April 1564) was the first printer in Zurich, notably for printing the Froschauer Bible, the Zwinglian Bible translation. His
workshop is the nucleus of the Orell Füssli publishing house.
</item 65>

<item 66>
Enos Bronson
Enos Bronson (March 31, 1774–April 22, 1823) was an American writer and newspaper publisher. A graduate of Yale College, he became the first head of the newly
founded Deerfield Academy.
</item 66>

<item 67>
Union Prayer Book
The Union Prayer Book was a Siddur published by the Central Conference of American Rabbis to serve the needs of the Reform Judaism movement in the United
States.
</item 67>

<item 68>
Bible translations into English
Partial Bible translations into languages of the English people can be traced back to the late 7th century, including translations into Old and Middle English.
More than 450 translations into English have been written.
</item 68>

<item 69>
Altar (Bible)
Altars (Hebrew: מזבח ‎ ‎, mizbeaḥ, ``a place of slaughter or sacrifice '') in the Hebrew Bible were typically made of earth (Exodus 20: 24) or unwrought stone
(20: 25). Altars were generally erected in conspicuous places (Genesis 22: 9; Ezekiel 6: 3; 2 Kings 23: 12; 16: 4; 23: 8) The first altar recorded in the Hebrew
Bible is that erected by Noah (Genesis 8: 20). Altars were erected by Abraham (Genesis 12: 7; 13: 4; 22: 9), by Isaac (Genesis 26: 25), by Jacob (33: 20; 35: 1
- 3), and by Moses (Exodus 17: 15, Adonai - nissi).
</item 69>

<item 70>
Psalter of Saint Louis
The Paris Psalter of St. Louis (Bibliothèque nationale de France MS Latin 10525) was made for Louis sometime between the death of his mother Blanche of Castile
in 1253 and his death in 1270. Done in the elaborate Rayonnant style and richly gilded, the manuscript contains 78 miniatures of Old Testament scenes starting
at the story of Cain and Abel and ending with the coronation of Saul, a calendar of feast days, prayers and the 150 psalms. The psalter is in excellent
condition and considered a relic of Louis IX, who was canonized in 1297.
</item 70>

<item 71>
Bible translations into English
Early Modern English Bible translations are of between about 1500 and 1800, the period of Early Modern English. This, the first major period of Bible
translation into the English language, began with the introduction of the Tyndale Bible. The first complete edition of his New Testament was in 1526. Tyndale
used the Greek and Hebrew texts of the New Testament (NT) and Old Testament (OT) in addition to Jerome's Latin translation. He was the first translator to use
the printing press -- this enabled the distribution of several thousand copies of his New Testament translation throughout England. Tyndale did not complete his
Old Testament translation. The first printed English translation of the whole bible was produced by Miles Coverdale in 1535, using Tyndale's work together with
his own translations from the Latin Vulgate or German text. After much scholarly debate it is concluded that this was printed in Antwerp and the colophon gives
the date as 4th October 1535. This first edition was adapted by Coverdale for his first ``authorised version '', known as the Great Bible, of 1539.
</item 71>

<item 72>
Huguenots
The first Huguenots to leave France sought freedom from persecution in Switzerland and the Netherlands.[citation needed] A group of Huguenots was part of the
French colonisers who arrived in Brazil in 1555 to found France Antarctique. A couple of ships with around 500 people arrived at the Guanabara Bay, present-day
Rio de Janeiro, and settled in a small island. A fort, named Fort Coligny, was built to protect them from attack from the Portuguese troops and Brazilian Native
Americans. It was an attempt to establish a French colony in South America. The fort was destroyed in 1560 by the Portuguese, who captured part of the
Huguenots. The Portuguese threatened the prisoners with death if they did not convert to Catholicism. The Huguenots of Guanabara, as they are now known,
produced a declaration of faith to express their beliefs to the Portuguese. This was their death sentence. This document, the Guanabara Confession of Faith,
became the first Protestant confession of faith in the whole of the Americas.[citation needed]
</item 72>

<item 73>
Princeps pastorum
Princeps pastorum (Latin for 'Prince of the shepherds') is the title of an encyclical letter promulgated by Pope John XXIII on 28 November 1959. It is derived
from a biblical passage: I Peter 5:4. In its English translation the letter opens with the phrase "On the day when "the Prince of the shepherds" entrusted to Us
His lambs and sheep". It refers to Jesus Christ.
</item 73>

<item 74>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 74>

<item 75>
Victor Heck
Victor Heck (born David Nordhaus, July 20, 1967 in St. Louis, Missouri) is an American editor and horror fiction author whose novels and short stories are
published under his pen name. He is the former owner/operator of DarkTales Publications. In 1999, Heck’s "The Asylum Volume 1: The Psycho Ward" was nominated
for the British Fantasy Award for Best Anthology.
</item 75>

<item 76>
Henry Scott Holland
While at St Paul's Cathedral Holland delivered a sermon in May 1910 following the death of King Edward VII, titled Death the King of Terrors, in which he
explores the natural but seemingly contradictory responses to death: the fear of the unexplained and the belief in continuity. It is from his discussion of the
latter that perhaps his best - known writing, Death is nothing at all, is drawn:
</item 76>

<item 77>
Gorleston Psalter
The Gorleston Psalter (British Library Manuscript Additional 49622) is a 14th-century manuscript notable for containing early music instruction and for its
humorous marginalia.
</item 77>

<item 78>
Charles Wilkins
Sir Charles Wilkins, KH, FRS (1749 -- 13 May 1836), was an English typographer and Orientalist, and founding member of The Asiatic Society. He is notable as the
first translator of Bhagavad Gita into English, and as the creator, alongside Panchanan Karmakar, of the first Bengali typeface. In 1788, Wilkins was elected a
member of the Royal Society.
</item 78>

<item 79>
Bible translations into English
Other early printed versions were the Geneva Bible (1560), notable for being the first Bible divided into verses; the Bishop's Bible (1568), which was an
attempt by Elizabeth I to create a new authorised version; and the Authorized King James Version of 1611.
</item 79>

<item 80>
Jehovah's Witnesses
As of August 2015, Jehovah's Witnesses report an average of 8.2 million publishers—the term they use for members actively involved in preaching—in 118,016
congregations. In 2015, these reports indicated over 1.93 billion hours spent in preaching and "Bible study" activity. Since the mid-1990s, the number of peak
publishers has increased from 4.5 million to 8.2 million. In the same year, they conducted "Bible studies" with over 9.7 million individuals, including those
conducted by Witness parents with their children. Jehovah's Witnesses estimate their current worldwide growth rate to be 1.5% per year.
</item 80>

<item 81>
Richard Stallman
In 1985, Stallman published the GNU Manifesto, which outlined his motivation for creating a free operating system called GNU, which would be compatible with
Unix. The name GNU is a recursive acronym for "GNU's Not Unix". Soon after, he started a nonprofit corporation called the Free Software Foundation to employ
free software programmers and provide a legal infrastructure for the free software movement. Stallman is the nonsalaried president of the FSF, which is a
501(c)(3) nonprofit organization founded in Massachusetts. Stallman popularized the concept of copyleft, a legal mechanism to protect the modification and
redistribution rights for free software. It was first implemented in the GNU Emacs General Public License, and in 1989 the first program-independent GNU General
Public License (GPL) was released. By then, much of the GNU system had been completed.
</item 81>

<item 82>
History of The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints traces its origins to western New York, where Joseph Smith, founder of the Latter Day Saint movement, was
raised. Joseph Smith gained a small following in the late 1820s as he was dictating the Book of Mormon, which he said was a translation of words found on a set
of ``golden plates ''that had been buried near his home in western New York by an indigenous American prophet. On April 6, 1830, in western New York, Smith
organized the religion's first legal church entity, the Church of Christ. The church rapidly gained a following, who viewed Smith as their prophet. The main
body of the church moved first to Kirtland, Ohio in the early 1830s, then to Missouri in 1838, where the 1838 Mormon War with other Missouri settlers ensued,
culminating in adherents being expelled from the state under Missouri Executive Order 44 signed by the governor of Missouri. After Missouri, Smith built the
city of Nauvoo, Illinois, near which Smith was killed.
</item 82>

<item 83>
Beyond the Grave
Beyond the Grave is the fourth book in "The 39 Clues" series first published in June 2, 2009 and written by Jude Watson. Thematically the novel uses Biblical
knowledge, prophecy, and spiritual topics to explore the afterlife. Amy and Dan Cahill, the protagonists, travel to Egypt because of a clue they discovered in
"The Sword Thief". The symbols in the middle of the book translate "Alistair was there the night they died."
</item 83>

<item 84>
Let there be light
``Let there be light ''is an English translation of the Hebrew יְהִי אוֹר ‎ (yehi 'or) found in Genesis 1: 3 of the Torah, the first part of the Hebrew Bible.
In Old Testament translations of the phrase, translations include the Greek phrase γενηθήτω φῶς (genēthētō phōs) and the Latin phrase fiat lux.
</item 84>

<item 85>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 85>

<item 86>
History of books
The first printing of books started in China and was during the Tang Dynasty (618 -- 907), but exactly when is not known. The oldest extant printed book is a
Tang Dynasty work of the Diamond Sutra and dates back to 868. When the Italian Catholic missionary Matteo Ricci visited Ming China, he wrote that there were
``exceedingly large numbers of books in circulation ''and noted that they were sold at very low prices.
</item 86>

<item 87>
Jehovah's Witnesses
Jehovah's Witnesses are perhaps best known for their efforts to spread their beliefs, most notably by visiting people from house to house, distributing
literature published by the Watch Tower Society in 700 languages. The objective is to start a regular "Bible study" with any person who is not already a member,
with the intention that the student be baptized as a member of the group; Witnesses are advised to consider discontinuing Bible studies with students who show
no interest in becoming members. Witnesses are taught they are under a biblical command to engage in public preaching. They are instructed to devote as much
time as possible to their ministry and are required to submit an individual monthly "Field Service Report". Baptized members who fail to report a month of
preaching are termed "irregular" and may be counseled by elders; those who do not submit reports for six consecutive months are termed "inactive".
</item 87>

<item 88>
Thomas Harrison (translator)
Thomas Harrison (1555, London – 1631) was an English Puritan scholar, a Vice-Master of Trinity College, Cambridge, and one of the translators for the King James
Version of the Bible.
</item 88>

<item 89>
Taito Kantonen
Taito A. Kantonen (24 April 1900 in Karstula, Finland – 26 April 1993 in Springfield, Ohio, United States) was a theologian. At the age of 3 he moved to the
United States, where he later attended Harvard University and received a degree in theology. He wrote many books including "Man in the Eyes of God".
</item 89>

<item 90>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 90>

<item 91>
Baptists
During the Protestant Reformation, the Church of England (Anglicans) separated from the Roman Catholic Church. There were some Christians who were not content
with the achievements of the mainstream Protestant Reformation. There also were Christians who were disappointed that the Church of England had not made
corrections of what some considered to be errors and abuses. Of those most critical of the Church's direction, some chose to stay and try to make constructive
changes from within the Anglican Church. They became known as "Puritans" and are described by Gourley as cousins of the English Separatists. Others decided they
must leave the Church because of their dissatisfaction and became known as the Separatists.
</item 91>

<item 92>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 92>

<item 93>
Divinum illud munus
Divinum illud munus (English title: On the Holy Spirit) is an encyclical issued by Pope Leo XIII on May 15, 1897. In the encyclical, Leo addresses "the
indwelling and miraculous power of the Holy Ghost; and the extent and efficiency of His action, both in the whole body of the Church and in the individual souls
of its members, through the glorious abundance of His divine graces." As such it serves as one of the precursors to the Catholic pneumatological renaissance of
the twentieth century.
</item 93>

<item 94>
Humanism
After 1517, when the new invention of printing made these texts widely available, the Dutch humanist Erasmus, who had studied Greek at the Venetian printing
house of Aldus Manutius, began a philological analysis of the Gospels in the spirit of Valla, comparing the Greek originals with their Latin translations with a
view to correcting errors and discrepancies in the latter. Erasmus, along with the French humanist Jacques Lefèvre d'Étaples, began issuing new translations,
laying the groundwork for the Protestant Reformation. Henceforth Renaissance humanism, particularly in the German North, became concerned with religion, while
Italian and French humanism concentrated increasingly on scholarship and philology addressed to a narrow audience of specialists, studiously avoiding topics
that might offend despotic rulers or which might be seen as corrosive of faith. After the Reformation, critical examination of the Bible did not resume until
the advent of the so-called Higher criticism of the 19th-century German Tübingen school.
</item 94>

<item 95>
The Final Testament of the Holy Bible
The Final Testament of the Holy Bible is a novel written by James Frey, published by Gagosian Gallery in 2011. The book is published in the UK by John Murray
with the shortened title "The Final Testament".
</item 95>

<item 96>
Jacques Duchaussoy
Jacques Duchaussoy is a French author of books on religion and literature. Among his works are "Bacon, Shakespeare ou Saint-Germain" (1962), a non-fiction book
that discussed the possibility of Francis Bacon ghost writing for Shakespeare and Cervantes; "Le Bestiaire divin ou la Symbolique des animaux" (1993, ); and "La
tradition primordiale dans les religions" (1990, ). He also wrote for the magazine "Atlantis.
</item 96>

<item 97>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 97>

<item 98>
Is Genesis History?
Del Tackett, the creator of Focus on the Family's ``The Truth Project '', narrates the film. The goal of Is Genesis History? is to make`` a positive case that
the Bible is historically reliable'' through looking at the differing views of and questions concerning the origin of Earth, the universe, and man. Interviewing
thirteen creation scientists, the narrator of the film argues that Genesis does portray real historical events. Other speakers include George Grant, Paul
Nelson, Douglas Petrovich, Marcus R. Ross, Andrew A. Snelling, and Kurt Wise.
</item 98>

<item 99>
Age of Enlightenment
The first significant work that expressed scientific theory and knowledge expressly for the laity, in the vernacular, and with the entertainment of readers in
mind, was Bernard de Fontenelle's Conversations on the Plurality of Worlds (1686). The book was produced specifically for women with an interest in scientific
writing and inspired a variety of similar works. These popular works were written in a discursive style, which was laid out much more clearly for the reader
than the complicated articles, treatises, and books published by the academies and scientists. Charles Leadbetter's Astronomy (1727) was advertised as "a Work
entirely New" that would include "short and easie  [sic] Rules and Astronomical Tables." The first French introduction to Newtonianism and the Principia was
Eléments de la philosophie de Newton, published by Voltaire in 1738. Émilie du Châtelet's translation of the Principia, published after her death in 1756, also
helped to spread Newton's theories beyond scientific academies and the university.
</item 99>

<item 100>
Abraham Davenport
Abraham Davenport (1715 – November 20, 1789) was an American politician who served in the Connecticut Governor's Council during the American Revolution, and as
a colonel in the Connecticut state militia. He is famous for his response to his colleagues during New England's Dark Day, which many feared was a sign that the
Last Judgment was approaching. His response was: "I am against adjournment. The day of judgment is either approaching, or it is not. If it is not, there is no
cause for an adjournment; if it is, I choose to be found doing my duty. I wish therefore that candles may be brought."
</item 100>
=== END ITEM id=46f4a2084dfd7e06 ===
