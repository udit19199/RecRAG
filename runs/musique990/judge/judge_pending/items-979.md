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

=== ITEM id=76464373bdfb69a3 ===
Gold sentences and facts:
Sentence 0: Keturah (Hebrew: קְטוּרָה ‎, Modern Ktura, Tiberian Qəṭûrā; possibly meaning ``incense '') was a concubine and wife of the Biblical patriarch Abraham. According to the Book of Genesis, Abraham married Keturah after the death of his first wife, Sarah. Abraham and Keturah had six sons.
  Fact 0.0: Keturah (Hebrew: קְטוּרָה, Modern Ktura, Tiberian Qəṭûrā) possibly means 'incense'.
  Fact 0.1: Keturah was a concubine of the Biblical patriarch Abraham.
  Fact 0.2: Keturah was a wife of the Biblical patriarch Abraham.
  Fact 0.3: According to the Book of Genesis, Abraham married Keturah after the death of his first wife, Sarah.
  Fact 0.4: Abraham and Keturah had six sons.
Sentence 1: Hagar is a biblical person in the Book of Genesis, handmaid of Sarah (the first wife of Abraham) and mother of Abraham's son Ishmael.
  Fact 1.0: Hagar is a biblical person in the Book of Genesis.
  Fact 1.1: Hagar was the handmaid of Sarah.
  Fact 1.2: Sarah was the first wife of Abraham.
  Fact 1.3: Hagar was the mother of Abraham's son Ishmael.

Retrieved items:
<item 1>
Ellen Hamlin
Ellen Vesta Emery Hamlin (September 14, 1835 – February 1, 1925) was the second wife of Vice President Hannibal Hamlin who served in the first term of the
administration of President Abraham Lincoln. They were married a year after the death of his first wife Sarah Jane Emery in 1855 who was also her half-sister.
She had two children with Hannibal Hamlin: Hannibal Emery, who later became the attorney general of Maine, and Frank. Hamlin also had four children from his
first marriage: George Hamlin, Charles Hamlin, Cyrus Hamlin, and Sarah Hamlin Batchelder.
</item 1>

<item 2>
Sarah (Mauro Scocco song)
"Sarah" is a song written and recorded by Mauro Scocco on the 1988 album "Mauro Scocco". The song charted at Svensktoppen for 14 veckor weeks between 7 October
1988-22 January 1989, topping the chart. The single was released in 1988, and topped the Swedish singles chart. Sarah also became the most popular Trackslistan
song of 1988.
</item 2>

<item 3>
Hagar
Hagar (/ heɪˈɡɑːr / hay - GAR; Hebrew: הָגָר, Modern Hagar, Tiberian Hāgār, of uncertain origin Arabic: هاجر ‎ ‎ Hājar; Latin: Agar) is a biblical person in the
Book of Genesis. She was an Egyptian handmaid of Sarai (Sarah), who gave her to Abraham to bear a child. The product of the union was Abraham's firstborn,
Ishmael, the progenitor of the Ishmaelites. Various commentators have connected her to the Hagrites, perhaps as their eponymous ancestor.
</item 3>

<item 4>
Mariem Hassan
Mariem Hassan (‎; May 1958 – 22 August 2015) was a Sahrawi singer and lyricist from Western Sahara. She usually sang in Hassaniyya, an Arabic dialect spoken
mostly in Western Sahara and Mauritania, and occasionally in Spanish. Her use of the Spanish language was related to the former status of Western Sahara as a
Spanish colony.
</item 4>

<item 5>
Enoch Arden law
The Enoch Arden law is a legal precedent in the United States that grants a divorce or a legal exemption so that a person can remarry, if his or her spouse has
been absent without explanation for a certain number of years, typically seven.
</item 5>

<item 6>
Harriet Arbuthnot
Born into the periphery of the British aristocracy and married to a politician and member of the establishment, she was perfectly placed to meet all the key
figures of the Regency and late Napoleonic eras. Recording meetings and conversations often verbatim, she has today become the "Mrs. Arbuthnot" quoted in many
biographies and histories of the era. Her observations and memories of life within the British establishment are not confined to individuals but document
politics, great events and daily life with an equal attention to detail, providing historians with a clear picture of the events described. Her diaries were
themselves finally published in 1950 as The Journal of Mrs Arbuthnot.
</item 6>

<item 7>
Sarah Stewart (author)
Sarah Stewart (born 1939) is an American author of children's books. She is married to David Small and lives in a manor house in Mendon, Michigan.
</item 7>

<item 8>
Margaret Tudor
Margaret Tudor (28 November 1489 – 18 October 1541) was Queen of Scots from 1503 until 1513 by marriage to James IV of Scotland and then, after her husband died
fighting the English, she became regent for their son James V of Scotland from 1513 until 1515. She was born at Westminster Palace as the eldest daughter of
King Henry VII of England and Elizabeth of York, and granddaughter of Margaret Beaufort, Edward IV of England and Queen Elizabeth Woodville. Margaret Tudor had
several pregnancies, but most of her children died young or were stillborn. As queen dowager she married Archibald Douglas, 6th Earl of Angus. Through her first
and second marriages, respectively, Margaret was the grandmother of both Mary, Queen of Scots, and Mary's second husband, Lord Darnley. Margaret's marriage in
1503 to James IV linked the royal houses of England and Scotland, which a century later resulted in the Union of the Crowns. Upon his ascent to the English
throne, Margaret's great-grandson, James VI and I, was the first person to be monarch of both Scotland and England.
</item 8>

<item 9>
Wife of Manoah
The wife of Manoah is an unnamed figure the Book of Judges. She is introduced in Judges 13:2 as barren woman. The angel of the Lord appears to her and tells her
she will have a son. She later gives birth to Samson.
</item 9>

<item 10>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 10>

<item 11>
Keturah
Keturah (Hebrew: קְטוּרָה ‎, Modern Ktura, Tiberian Qəṭûrā; possibly meaning ``incense '') was a concubine and wife of the Biblical patriarch Abraham. According
to the Book of Genesis, Abraham married Keturah after the death of his first wife, Sarah. Abraham and Keturah had six sons.
</item 11>

<item 12>
Aragorn
2931 Death 1 March, F.A. 120 (age 210) Once Owned Andúril Ring of Barahir Sceptre of Annúminas Notable Aliases Elessar (Elfstone) Telcontar (``Strider '')
Thorongil (`` Eagle of the Star'') Estel (``Hope '') Family Spouse (s) Arwen Parentage Arathorn II and Gilraen; Elrond (foster father) Children Eldarion, at
least two daughters Other Notable Relations Isildur Anárion Elendil Elros Book Appearances The Fellowship of the Ring The Two Towers The Return of the King
Portrayed By Viggo Mortensen Major character in The Fellowship of the Ring The Two Towers The Return of the King Portrayals in adaptations The Lord of the
Rings: The Fellowship of the Ring (film) The Lord of the Rings: The Two Towers (film) The Lord of the Rings: The Return of the King (film)
</item 12>

<item 13>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 13>

<item 14>
Isabel Stuart
Isabel Stuart (28 August 1676 – 2 March 1681), also called Isabella, was a daughter of the future King James II of England and his second wife, Mary of Modena.
</item 14>

<item 15>
Rebecca
Rebecca appears in the Hebrew Bible as the wife of Isaac and the mother of Jacob and Esau. According to biblical tradition, Rebecca was the daughter of Bethuel
the Aramean from Paddan Aram, also called Aram - Naharaim, and sister of Laban the Aramean. She was the grand daughter of Milcah (Sarah's sister according to
Talmudic teachings) and Nahor (brother of Abraham). Rebecca and Isaac were one of the four couples that some believe are buried in the Cave of the Patriarchs,
the other three being Adam and Eve, Abraham and Sarah, and Jacob and Leah.
</item 15>

<item 16>
Esther
Esther Queen of Persia Queen Esther (1879) by Edwin Long Queen of Persia Reign c. 479 -- c. 465 BC Coronation c. 479 Predecessor Vashti Hadassah c. 492 BC
Achaemenid Empire Burial Hamadan, Iran Spouse King Xerxes I of Persia House Persia Father Abihail (biological), Mordecai (adoptive) Religion Judaism
</item 16>

<item 17>
Fastrada
Fastrada became the third wife of Charlemagne, marrying him in October 783 at Worms, Germany, a few months after Queen Hildegard’s death. A probable reason
behind the marriage was to solidify a Frankish alliance east of the Rhine when Charles was still fighting the Saxons.
</item 17>

<item 18>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 18>

<item 19>
Banu Amela
They trace their genealogy back to Amela bin Saba'a bin Yashjeb bin Ya'arib bin Qahtan who left Yemen after the fourth destruction of the Marib Dam around 200
B.C. They dwelled in Jordan and Syria settling the southern highlands and eastern valley of modern Lebanon.
</item 19>

<item 20>
Abraham A. Haring House
Abraham A. Haring House is located in Rockleigh, Bergen County, New Jersey, United States. The house was built in 1758 and was added to the National Register of
Historic Places on January 10, 1983.
</item 20>

<item 21>
Sigrid Brahe
Sigrid Brahe was the daughter of count Per Brahe the Elder and Beata Stenbock and niece of queen dowager Catherine Stenbock, and sister of Erik Brahe
(1552–1614), Gustaf Brahe (1558–1615), Margareta Brahe (1559–1638), Magnus Brahe (1564–1633) and Abraham Brahe (1569–1630). After the death of queen Catherine
Jagiellon in 1583, king John III of Sweden had plans to marry her, but gave up the plan in consideration for the opposition of his siblings and instead married
Gunilla Bielke in 1585. Instead, her family engaged her to count Erik Bielke af Åkerö upon the wish of the family and queen Gunilla Bielke. The engagement was
made against the will of Sigrid Brahe, who was in love with baron Johan Nilsson Gyllenstierna.
</item 21>

<item 22>
Hetepheres II
During the reign of Khufu, Hetepheres II married her brother, the Crown Prince Kawab, with whom she had at least one child, a daughter named Meresankh III.
After the death of her first husband, she married another of her brothers, Djedefra who later succeeded Khufu as king of Egypt.
</item 22>

<item 23>
Incest in the Bible
In ancient times, tribal nations preferred endogamous marriage -- marriage to one's relatives; the ideal marriage was usually that to a cousin, and it was often
forbidden for an eldest daughter to even marry outside the family. Marriage to a half - sister, for example, is considered incest by most nations today, but was
common behaviour for Egyptian pharaohs; similarly, the Book of Genesis portrays Sarah as marrying Abraham, her half - brother, without criticising the close
genetic relationship between them, and the Book of Samuel treats the marriage of a royal prince to his half - sister as unusual, rather than wicked.
</item 23>

<item 24>
Iscah
Iscah ( – "Yiskāh"; ) is the daughter of Haran and the niece of Abraham in the Book of Genesis. The passage in which Iscah is mentioned is extremely brief. As a
result rabbinical scholars have developed theories to explain it, typically adopting the claim that Iscah was an alternate name for Sarah (Sarai), the wife of
Abraham, particularly that it denoted her role as a prophetess.
</item 24>

<item 25>
An-Nasir Dawud
An-Nasir Dawud was the son of Al-Mu'azzam, the Ayyubid Sultan of Damascus from 1218 to 1227. On his father's death, An-Nasir succeeded, but soon faced
opposition from his uncle, Al-Kamil of Egypt, who made war on him, conquering Jerusalem and Nablus. An-Nasir appealed for help to his other uncle, Al-Ashraf,
ruler of Harran. Al-Ashraf, however, betrayed his nephew, coming to an agreement with Al-Kamil to divide An-Nasir's lands between them - Al-Ashraf would take
Damascus and the north, while Al-Kamil took control of Palestine.
</item 25>

<item 26>
Ahmose-Henuttamehu
Ahmose-Henuttamehu was a daughter of Pharaoh Seqenenre Tao by his sister-wife Ahmose Inhapy. She was probably married to her half-brother Pharaoh Ahmose I,
since her titles include King’s Wife ("hmt-nisw"), Great King’s Wife ("hmt-niswt-wrt"), King’s Daughter ("s3t-niswt") and King’s Sister ("snt-niswt").
Ahmose-Henuttamehu was a half-sister to the Great Royal Wife and God's Wife of Amun Ahmose-Nefertari.
</item 26>

<item 27>
Hagar Olsson
Alli Hagar Olsson (born 16 September 1893 in Kustavi, dead 21 February 1978 in Helsinki) was a Swedish-speaking Finnish writer, literary critic, playwright and
translator.
</item 27>

<item 28>
Gomer
Gomer (גֹּמֶר, Standard Hebrew "Gómer", Tiberian Hebrew "Gōmer", ; ) was the eldest son of Japheth (and of the Japhetic line), and father of Ashkenaz, Riphath,
and Togarmah, according to the "Table of Nations" in the Hebrew Bible (Genesis 10).
</item 28>

<item 29>
Sarah
Sarah or Sara is a matriarch in the Hebrew Bible, who is the wife of Abraham and the mother of Isaac. She is described once as Abraham's sister, and another
time as his half -- sister, each in a context where Abraham is dealing with a ruler whom Abraham fears will take her.
</item 29>

<item 30>
Hagar (disambiguation)
Hagar is a biblical person in the Book of Genesis, handmaid of Sarah (the first wife of Abraham) and mother of Abraham's son Ishmael.
</item 30>

<item 31>
Sarah McLeod
Sarah McLeod (born 18 July 1971) is a New Zealand film and television actress. Her most notable role was in the Peter Jackson films The Lord of the Rings: The
Fellowship of the Ring and The Lord of the Rings: The Return of the King as Rosie Cotton, a female hobbit who marries Samwise Gamgee. Her daughter Maisy played
Rosie and Sam's baby. McLeod also co-starred in the New Zealand soap opera Shortland Street as Cindy Watson from 2008 to 2009.
</item 31>

<item 32>
Hans Jacob Hess
John Jacob Hess was born in Wald, Zurich, Switzerland on May 17, 1584 to Hans Heinrich Hess, a bailiff, (1534–1587) and Adelheid Kuntz (1546–1585). He had eight
older full siblings: Margaretha, Christian, Matheus, Hans, Elsy, Margaretha, Heinrich, and Dorothea; five older half-siblings from his father's first two
marriages: Adelheid, Barbara, Veronica, Catharina and Anna; and one younger half-brother, Hans, from his father's fourth marriage.
</item 32>

<item 33>
Vipsania Marcella
Vipsania Marcella Agrippina or Marcellina or Vipsania Tertia (born 27 BC or later) was perhaps the only daughter of Roman statesman Marcus Vipsanius Agrippa by
his second wife Claudia Marcella Major. If so, she was the first grandchild to Octavia Minor and first great-niece to Roman Emperor Augustus. If she truly had
the name Marcella, there is no way that she was a daughter of Agrippa's first wife, Caecilia Attica. She and her elder sister Vipsania Agrippina were married
off to Quintus Haterius (cos. 5 BC), Publius Quinctilius Varus (cos. 13 BC) and Tiberius (also cos. 13 BC) respectively. Cornelius Nepos "Att". 19 records the
birth of Tiberius's future wife before the death of Atticus. She and Haterius had a son, Q. Haterius Agrippa, who was consul in AD 22 at a youthful age
(probably the legal minimum of age 33 with a ten-year dispensation as a grandson of Agrippa).
</item 33>

<item 34>
Atalia
The original Athaliah was a Biblical queen of Judea, whom the Bible presents as a tyrannical usurper and idolater. Used, though not commonly, as a female first
name in Israel, Atalia is a secularist name associated with the sector of Israeli society which tends to rebel against old traditions and conventions and seek
new ways. This meaning is obvious to Israeli audiences, and clearly has some relevance to the film's themes.
</item 34>

<item 35>
Sarah Burney
Sarah Harriet Burney (29 August 1772 – 8 February 1844) was an English novelist, the daughter of musicologist and composer Charles Burney, and half-sister of
the novelist and diarist Frances Burney (Madame d'Arblay). She had some intermittent success with her novels.
</item 35>

<item 36>
Hapi (Son of Horus)
Hapi, sometimes transliterated as Hapy, is one of the Four sons of Horus in ancient Egyptian religion, depicted in funerary literature as protecting the throne
of Osiris in the Underworld. Hapi was the son of Heru-ur and Isis or Serqet. He is not to be confused with another god of the same name. He is commonly depicted
with the head of a hamadryas baboon, and is tasked with protecting the lungs of the deceased, hence the common depiction of a hamadryas baboon head sculpted as
the lid of the canopic jar that held the lungs. Hapi is in turn protected by the goddess Nephthys. When his image appears on the side of a coffin, he is usually
aligned with the side intended to face north. When embalming practices changed during the Third Intermediate Period and the mummified organs were placed back
inside the body, an amulet of Hapi would be included in the body cavity.
</item 36>

<item 37>
Sarah Osborne
All three women were considered social outcasts, albeit for different reasons. Tituba was an enslaved woman for Samuel Parris and his family; she and Sarah Good
were both poor women, whereas Osborne was not. Osborne had not attended church in almost three years due to a long illness, and was still dealing with legal
issues with the Putnam family. The accusations against Osborne likely were the product of powerful suggestions from the Putnam family. The warrant for Sarah
Osborne's arrest was written for March 1, 1692. She was to be placed in the Boston jails for the duration of her examinations and trials and was sent to Boston
along with Tituba and Sarah Good on March 7th, 1692. During her examinations, she claimed she was innocent and denied being involved with evil spirits or
hurting the children. She did not confess, nor did she accuse anyone else. This contrasts Tituba's account, who confessed to witchcraft and claimed that Osborne
and Sarah Good participated in witchcraft with her. Osborne died in jail on May 10, 1692, believed to have been 49 years of age.
</item 37>

<item 38>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 38>

<item 39>
Lot's wife
In the Bible, Lot's wife is a figure first mentioned in Genesis 19. The Book of Genesis describes how she became a pillar of salt after she looked back at
Sodom. She is called ``Ado ''or`` Edith'' in some Jewish traditions, but is not named in the Bible. She is also referred to in the deuterocanonical books at
Wisdom 10: 7 and the New Testament at Luke 17: 32. Islamic accounts also talk about the wife of Prophet Lut (Lot) when mentioning 'People of Lut'.
</item 39>

<item 40>
Abraham Shimonaya
Mar Abraham Shimonaya (or "Shem'onaya", circa 1862–1915) was a Bishop of the Assyrian Church of the East who converted to Catholicism in 1903 and joined the
Chaldean Catholic Church. Between 1903 and his death in 1915 he was bishop of the Chaldean diocese of Hakkari.
</item 40>

<item 41>
Mary, mother of Jesus
Mary is also depicted as being present among the women at the crucifixion during the crucifixion standing near "the disciple whom Jesus loved" along with Mary
of Clopas and Mary Magdalene,[Jn 19:25-26] to which list Matthew 27:56 adds "the mother of the sons of Zebedee", presumably the Salome mentioned in Mark 15:40.
This representation is called a Stabat Mater. While not recorded in the Gospel accounts, Mary cradling the dead body of her son is a common motif in art, called
a "pietà" or "pity".
</item 41>

<item 42>
Margaret Knox
Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17
years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
</item 42>

<item 43>
Callie Torres
Callie and Arizona have a five - year relationship, ultimately marrying in the seventh season and divorcing in the eleventh season. Callie starts a new
relationship with Penny Blake and leaves to go to New York with her in the twelfth - season finale. Shonda Rhimes spoke on Ramirez's abrupt departure, saying,
``This one was different because it was n't a big planned thing. I had a different plan going and when Sara came in and said, 'I really need to take this
break,' I was lucky that we'd shot the end of the season with her going to New York. ''
</item 43>

<item 44>
Rotrude
Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to
Hildegard.
</item 44>

<item 45>
Hamma Hammami
Hamma Hammami was born on 8 January 1952 in El Aroussa, Tunisia. He is married to the human rights lawyer Radhia Nasraoui. Together they have three daughters,
Nadia, Oussaïma and Sarah.
</item 45>

<item 46>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 46>

<item 47>
John, King of England
The new peace would only last for two years; war recommenced in the aftermath of John's decision in August 1200 to marry Isabella of Angoulême. In order to
remarry, John first needed to abandon Isabel, Countess of Gloucester, his first wife; John accomplished this by arguing that he had failed to get the necessary
papal permission to marry Isabel in the first place – as a cousin, John could not have legally wed her without this. It remains unclear why John chose to marry
Isabella of Angoulême. Contemporary chroniclers argued that John had fallen deeply in love with Isabella, and John may have been motivated by desire for an
apparently beautiful, if rather young, girl. On the other hand, the Angoumois lands that came with Isabella were strategically vital to John: by marrying
Isabella, John was acquiring a key land route between Poitou and Gascony, which significantly strengthened his grip on Aquitaine.[nb 5]
</item 47>

<item 48>
Hamaar Sautan Hamaar Saheli
Hamaar Sautan Hamaar Saheli follows the journey of two women in rural North India. Chanda is a lively tribal girl who is forcefully married off by her alcoholic
father to the elder, womanizing Thakur Nirbhay Singh. After marriage, Chanda discovers that Nirbhay is already married to the docile and submissive Asha. This
is a story of how the two women unite to fight against the man who has deceived them both.
</item 48>

<item 49>
The Prince of Egypt
Ofra Haza as Yocheved, the mother of Miriam and Aaron and birth mother of Moses. She also sang her character's number, ``Deliver Us '', in seventeen other
languages for the film's dubbing)
</item 49>

<item 50>
Aeson
During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias
murdered their infant son Promachus.
</item 50>
=== END ITEM id=76464373bdfb69a3 ===

=== ITEM id=5fc34f0a6ce935ed ===
Gold sentences and facts:
Sentence 0: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 0.0: Warner Bros. Records has the parent company Warner Music Group.
  Fact 0.1: Warner Bros. Records was founded on March 19, 1958.
  Fact 0.2: Warner Bros. Records was founded 60 years ago.
  Fact 0.3: Warner Bros. Records was founded by James Conkling.
  Fact 0.4: Warner Bros. Records is self-distributed in the US.
  Fact 0.5: Warner Bros. Records is distributed outside the US by WEA International.
  Fact 0.6: Warner Bros. Records re-issues are distributed by Rhino Entertainment Company.
  Fact 0.7: Warner Bros. Records has the genre listed as various.
  Fact 0.8: Warner Bros. Records has country of origin United States.
  Fact 0.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 0.10: Warner Bros. Records has the official website warnerbrosrecords.com.
Sentence 1: "Just Got Started Lovin' You" is a song co-written and recorded by American country music artist James Otto. It was released in July 2007 as the first single from his album "Sunset Man". On the Hot Country Songs chart dated for May 17, 2008, the song has also become Otto's first (and to date, his only) number-one hit. The song was also the number one song on Billboard's year-end 2008 Hot Country Songs chart.
  Fact 1.0: 'Just Got Started Lovin' You' is a song.
  Fact 1.1: 'Just Got Started Lovin' You' was co-written by American country music artist James Otto.
  Fact 1.2: 'Just Got Started Lovin' You' was recorded by American country music artist James Otto.
  Fact 1.3: 'Just Got Started Lovin' You' was released in July 2007.
  Fact 1.4: 'Just Got Started Lovin' You' was released as the first single from the album 'Sunset Man'.
  Fact 1.5: On the Hot Country Songs chart dated May 17, 2008, 'Just Got Started Lovin' You' reached number one.
  Fact 1.6: 'Just Got Started Lovin' You' is James Otto's first number-one hit.
  Fact 1.7: 'Just Got Started Lovin' You' is James Otto's only number-one hit to date.
  Fact 1.8: 'Just Got Started Lovin' You' was the number one song on Billboard's year-end 2008 Hot Country Songs chart.
Sentence 2: Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
  Fact 2.0: Sunset Man is the second studio album from American country music singer James Otto.
  Fact 2.1: Sunset Man was released April 8, 2008.
  Fact 2.2: Sunset Man was released on Warner Bros. Records.
  Fact 2.3: The lead-off single from Sunset Man is 'Just Got Started Lovin' You'.
  Fact 2.4: 'Just Got Started Lovin' You' reached number one on the Billboard Hot Country Songs charts in May 2008.
  Fact 2.5: 'For You' was a single from Sunset Man.
  Fact 2.6: 'These Are the Good Ole Days' was a single from Sunset Man.
  Fact 2.7: 'For You' peaked in the mid-30s.
  Fact 2.8: 'These Are the Good Ole Days' peaked in the mid-30s.
  Fact 2.9: As of May 2010, Sunset Man has sold 389,000 according to Nielsen SoundScan.

Retrieved items:
<item 1>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 1>

<item 2>
Just Got Started Lovin' You
"Just Got Started Lovin' You" is a song co-written and recorded by American country music artist James Otto. It was released in July 2007 as the first single
from his album "Sunset Man". On the Hot Country Songs chart dated for May 17, 2008, the song has also become Otto's first (and to date, his only) number-one
hit. The song was also the number one song on Billboard's year-end 2008 Hot Country Songs chart.
</item 2>

<item 3>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 3>

<item 4>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 4>

<item 5>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 5>

<item 6>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 6>

<item 7>
Sunset Man
Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just
Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole
Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
</item 7>

<item 8>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 8>

<item 9>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 9>

<item 10>
Sony Music
Wallerstein, who was promoted at the end of 1947 from president to chairman of the record company, restored Columbia's status as a leading record company and
spearheaded the successful introduction of the long playing (LP) record before he retired as Columbia's chairman in 1951. James Conkling then became head of
Columbia Records. Also in 1951, Columbia severed its ties with the EMI-owned record label of the same name and began a UK distribution deal with Philips
Records, whereas Okeh Records continued to be distributed by EMI on the Columbia label.
</item 10>
=== END ITEM id=5fc34f0a6ce935ed ===

=== ITEM id=5cd0d533101df34f ===
Gold sentences and facts:
Sentence 0: Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of their time in political debates,advertisements and political parties programs.
  Fact 0.0: Media in Pristina followed all elections held in Kosova.
  Fact 0.1: Media in Pristina had a great impact on the Kosova local elections of 2013.
  Fact 0.2: In the Kosova local elections of 2013, media dedicated most of their time to political debates, advertisements, and political parties' programs.
Sentence 1: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 1.0: Serbian, pronounced [sr̩̂pskiː], is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 1.1: Serbian is the official language of Serbia.
  Fact 1.2: Serbian is co-official in the territory of Kosovo.
  Fact 1.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 1.4: Serbian is a recognized minority language in Montenegro.
  Fact 1.5: Serbian is spoken by the relative majority of the population in Montenegro.
  Fact 1.6: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
Sentence 2: Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 – the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a massive celebration.
  Fact 2.0: Every year a 'Brotherhood and Unity' relay race is organized in Montenegro, Macedonia, and Serbia.
  Fact 2.1: The Brotherhood and Unity relay race ends at the House of Flowers in Belgrade on May 25.
  Fact 2.2: The House of Flowers in Belgrade is the final resting place of Tito.
  Fact 2.3: At the same time, runners in Slovenia, Croatia, and Bosnia and Herzegovina set off for Kumrovec.
  Fact 2.4: Kumrovec is Tito's birthplace in northern Croatia.
  Fact 2.5: The relay is a left-over from Yugoslav times.
  Fact 2.6: In Yugoslav times, young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a massive celebration.
Sentence 3: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia. The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
  Fact 3.0: Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film.
  Fact 3.1: The film Belgrade was directed by Boris Malagurski.
  Fact 3.2: The film Belgrade is about Belgrade, the capital of Serbia.
  Fact 3.3: The documentary film Belgrade had its world premiere on 19 October 2013 at Sava Centar in Belgrade.
  Fact 3.4: The documentary film Belgrade was aired on Radio Television Serbia on 20 October 2014.

Retrieved items:
<item 1>
Donja Borina
Donja Borina () is a village in Serbia. It is situated in the Mali Zvornik municipality, in the Mačva District of Central Serbia. The village has a Serb ethnic
majority and its population was 1,731 in 2002.
</item 1>

<item 2>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 2>

<item 3>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 3>

<item 4>
San Marino–Serbia relations
San Marino has an embassy in Belgrade while Serbia covers San Marino from an embassy in Rome. The Ambassador of San Marino to Serbia is Ubaldo Livolsi. The
Ambassador of Serbia to Italy accredited on non-residential basis to San Marino is Sanda Rašković Ivić. Ambassador Livolsi presented his Letters of Credence on
February 2, 2005.
</item 4>

<item 5>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 5>

<item 6>
Andrićev Venac
Andrićev Venac (; ) is a street and the surrounding urban neighborhood of Belgrade, the capital of Serbia. It is located in Belgrade's municipality of Stari
Grad. As the official seat of the President of Serbia is located in it, it became synonymous for the politics of the president.
</item 6>

<item 7>
Banja Monastery
Banja Monastery () is a Serbian Orthodox Monastery located near Priboj, Serbia. Monastery Banja presents Cultural Monument of Exceptional Importance in Serbia.
</item 7>

<item 8>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 8>

<item 9>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 9>

<item 10>
Josip Broz Tito
Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 –
the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern
Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a
massive celebration.
</item 10>
=== END ITEM id=5cd0d533101df34f ===

=== ITEM id=c970325f05c65d89 ===
Gold sentences and facts:
Sentence 0: The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang (consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions of China).
  Fact 0.0: The Axis states which assisted Japan included the authoritarian government of Thailand in World War II.
  Fact 0.1: The Thai government quickly formed a temporary alliance with the Japanese in 1941.
  Fact 0.2: The Japanese forces were already invading the peninsula of southern Thailand when the Thai government formed the alliance with them.
  Fact 0.3: The Phayap Army sent troops to invade and occupy northeastern Burma.
  Fact 0.4: Northeastern Burma was former Thai territory that had been annexed by Britain much earlier.
  Fact 0.5: The Japanese puppet states of Manchukuo and Mengjiang were also involved.
  Fact 0.6: Manchukuo consisted of most of Manchuria.
  Fact 0.7: Mengjiang consisted of parts of Inner Mongolia.
  Fact 0.8: The collaborationist Wang Jingwei regime was also involved.
  Fact 0.9: The Wang Jingwei regime controlled the coastal regions of China.
Sentence 1: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong Khaem District of Bangkok.
  Fact 1.0: Bang Bon (Thai: บางบอน) is one of the 50 districts (khet) of Bangkok, Thailand.
  Fact 1.1: Bang Bon is pronounced [bāːŋ bɔ̄ːn].
  Fact 1.2: The neighbours of Bang Bon, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok.
  Fact 1.3: Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province are neighbours of Bang Bon.
  Fact 1.4: Nong Khaem District of Bangkok is a neighbour of Bang Bon.
Sentence 2: He made significant career progress through the court of King Vajiravudh, but left government office to work privately as the country was going through political change which abolished absolute monarchy and decreased government employment of foreigners. However, by adopting a Thai identity and way of life, marrying a Thai woman and settling down permanently, Manfredi remained a relevant and respected figure in Thai architecture, and later became a lecturer at Chulalongkorn University. His works include various royal residences and public institutions, ranging in style from Venetian Gothic to modernist, and incorporated Thai traditional styles as well. He contributed to much of Bangkok's architectural heritage, but no complete records of his works were kept.
  Fact 2.0: Manfredi made significant career progress through the court of King Vajiravudh.
  Fact 2.1: Manfredi left government office to work privately as the country was going through political change which abolished absolute monarchy.
  Fact 2.2: The political change also decreased government employment of foreigners.
  Fact 2.3: Manfredi adopted a Thai identity and way of life.
  Fact 2.4: Manfredi married a Thai woman and settled down permanently.
  Fact 2.5: Manfredi remained a relevant and respected figure in Thai architecture.
  Fact 2.6: Manfredi later became a lecturer at Chulalongkorn University.
  Fact 2.7: Manfredi's works include various royal residences and public institutions.
  Fact 2.8: Manfredi's works ranged in style from Venetian Gothic to modernist.
  Fact 2.9: Manfredi's works incorporated Thai traditional styles as well.
  Fact 2.10: Manfredi contributed to much of Bangkok's architectural heritage.
  Fact 2.11: No complete records of Manfredi's works were kept.

Retrieved items:
<item 1>
Molotov–Ribbentrop Pact
In an effort to demonstrate peaceful intentions toward Germany, on 13 April 1941, the Soviets signed a neutrality pact with Axis power Japan. While Stalin had
little faith in Japan's commitment to neutrality, he felt that the pact was important for its political symbolism, to reinforce a public affection for Germany.
Stalin felt that there was a growing split in German circles about whether Germany should initiate a war with the Soviet Union. Stalin did not know that Hitler
had been secretly discussing an invasion of the Soviet Union since summer 1940, and that Hitler had ordered his military in late 1940 to prepare for war in the
east regardless of the parties' talks of a potential Soviet entry as a fourth Axis Power.
</item 1>

<item 2>
Eritrea
In 1922, Benito Mussolini's rise to power in Italy brought profound changes to the colonial government in Italian Eritrea. After il Duce declared the birth of
the Italian Empire in May 1936, Italian Eritrea (enlarged with northern Ethiopia's regions) and Italian Somaliland were merged with the just conquered Ethiopia
in the new Italian East Africa (Africa Orientale Italiana) administrative territory. This Fascist period was characterized by imperial expansion in the name of
a "new Roman Empire". Eritrea was chosen by the Italian government to be the industrial center of Italian East Africa.
</item 2>

<item 3>
Modern history
A series of international crises strained the League to its limits, the earliest being the invasion of Manchuria by Japan and the Abyssinian crisis of 1935/36
in which Italy invaded Abyssinia, one of the only free African nations at that time. The League tried to enforce economic sanctions upon Italy, but to no avail.
The incident highlighted French and British weakness, exemplified by their reluctance to alienate Italy and lose her as their ally. The limited actions taken by
the Western powers pushed Mussolini's Italy towards alliance with Hitler's Germany anyway. The Abyssinian war showed Hitler how weak the League was and
encouraged the remilitarization of the Rhineland in flagrant disregard of the Treaty of Versailles. This was the first in a series of provocative acts
culminating in the invasion of Poland in September 1939 and the beginning of the Second World War.
</item 3>

<item 4>
Italian Eritrea
Benito Mussolini's rise to power in Italy in 1922 brought profound changes to the colonial government in Eritrea. After "il Duce" declared the birth of Italian
Empire in May 1936, Italian Eritrea (enlarged with northern Ethiopia's regions) and Italian Somaliland were merged with the just conquered Ethiopia in the new
Italian East Africa ("Africa Orientale Italiana") administrative territory. This Fascist period was characterized by imperial expansion in the name of a "new
Roman Empire".
</item 4>

<item 5>
Great power
When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since
1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the
United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred
as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as
the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along
with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
</item 5>

<item 6>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 6>

<item 7>
Pacific War
By 1937, Japan controlled Manchuria and was ready to move deeper into China. The Marco Polo Bridge Incident on 7 July 1937 provoked full-scale war between China
and Japan. The Nationalist and Communist Chinese suspended their civil war to form a nominal alliance against Japan, and the Soviet Union quickly lent support
by providing large amount of materiel to Chinese troops. In August 1937, Generalissimo Chiang Kai-shek deployed his best army to fight about 300,000 Japanese
troops in Shanghai, but, after three months of fighting, Shanghai fell. The Japanese continued to push the Chinese forces back, capturing the capital Nanking in
December 1937 and committed which was known as Nanking Massacre. In March 1938, Nationalist forces won their first victory at Taierzhuang. but then the city of
Xuzhou was taken by Japanese in May. In June 1938, Japan deployed about 350,000 troops to invade Wuhan and captured it in October. The Japanese achieved major
military victories, but world opinion—in particular in the United States—condemned Japan, especially after the Panay Incident.
</item 7>

<item 8>
Giuseppe Pella
Giuseppe Pella (18 April 1902 – 31 May 1981) was an Italian Christian Democratic politician who served as the 31st Prime Minister of Italy from 1953 to 1954. He
was also President of the European Parliament from 1954 to 1956 after the death of Alcide De Gasperi. His economic and monetary policies in the ministry of
finance based Italian reconstruction solidly on the best liberal traditions of Western capitalism.
</item 8>

<item 9>
Imperialism
During the First Sino-Japanese War in 1894, Japan absorbed Taiwan. As a result of the Russo-Japanese War in 1905, Japan took part of Sakhalin Island from
Russia. Korea was annexed in 1910. During World War I, Japan took German-leased territories in China’s Shandong Province, as well as the Mariana, Caroline, and
Marshall Islands. In 1918, Japan occupied parts of far eastern Russia and parts of eastern Siberia as a participant in the Siberian Intervention. In 1931 Japan
conquered Manchuria from China. During the Second Sino-Japanese War in 1937, Japan's military invaded central China and by the end of the Pacific War, Japan had
conquered much of the Far East, including Hong Kong, Vietnam, Cambodia, Myanmar, the Philippines, Indonesia, part of New Guinea and some islands of the Pacific
Ocean. Japan also invaded Thailand, pressuring the country into a Thai/Japanese alliance. Its colonial ambitions were ended by the victory of the United States
in the Second World War and the following treaties which remanded those territories to American administration or their original owners.
</item 9>

<item 10>
Military history of Italy during World War II
On 10 June 1940, as the French government fled to Bordeaux during the German invasion, declaring Paris an open city, Mussolini felt the conflict would soon end
and declared war on Britain and France. As he said to the Army's Chief - of - Staff, Marshal Badoglio:
</item 10>

<item 11>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 11>

<item 12>
Qing dynasty
On 12 February 1912, after rounds of negotiations, Longyu issued an imperial edict bringing about the abdication of the child emperor Puyi. This brought an end
to over 2,000 years of Imperial China and began an extended period of instability of warlord factionalism. The unorganized political and economic systems
combined with a widespread criticism of Chinese culture led to questioning and doubt about the future. In the 1930s, the Empire of Japan invaded Northeast China
and founded Manchukuo in 1932, with Puyi, as the emperor. After the invasion by the Soviet Union, Manchukuo collapsed in 1945.
</item 12>

<item 13>
Samurai
Following the Battle of Hakusukinoe against Tang China and Silla in 663 AD that led to a Japanese retreat from Korean affairs, Japan underwent widespread
reform. One of the most important was that of the Taika Reform, issued by Prince Naka no Ōe (Emperor Tenji) in 646 AD. This edict allowed the Japanese
aristocracy to adopt the Tang dynasty political structure, bureaucracy, culture, religion, and philosophy. As part of the Taihō Code, of 702 AD, and the later
Yōrō Code, the population was required to report regularly for census, a precursor for national conscription. With an understanding of how the population was
distributed, Emperor Mommu introduced a law whereby 1 in 3–4 adult males was drafted into the national military. These soldiers were required to supply their
own weapons, and in return were exempted from duties and taxes. This was one of the first attempts by the Imperial government to form an organized army modeled
after the Chinese system. It was called "Gundan-Sei" (軍団制) by later historians and is believed to have been short-lived.[citation needed]
</item 13>

<item 14>
Ercole Manfredi
He made significant career progress through the court of King Vajiravudh, but left government office to work privately as the country was going through
political change which abolished absolute monarchy and decreased government employment of foreigners. However, by adopting a Thai identity and way of life,
marrying a Thai woman and settling down permanently, Manfredi remained a relevant and respected figure in Thai architecture, and later became a lecturer at
Chulalongkorn University. His works include various royal residences and public institutions, ranging in style from Venetian Gothic to modernist, and
incorporated Thai traditional styles as well. He contributed to much of Bangkok's architectural heritage, but no complete records of his works were kept.
</item 14>

<item 15>
Pacific War
The Manchurian Strategic Offensive Operation began on 9 August 1945, with the Soviet invasion of the Japanese puppet state of Manchukuo and was the last
campaign of the Second World War and the largest of the 1945 Soviet–Japanese War which resumed hostilities between the Soviet Union and the Empire of Japan
after almost six years of peace. Soviet gains on the continent were Manchukuo, Mengjiang (Inner Mongolia) and northern Korea. The rapid defeat of Japan's
Kwantung Army has been argued to be a significant factor in the Japanese surrender and the end of World War II, as Japan realized the Soviets were willing and
able to take the cost of invasion of its Home Islands, after their rapid conquest of Manchuria and Invasion of South Sakhalin island.
</item 15>

<item 16>
Meiji (era)
The Meiji government assured the foreign powers that it would follow the old treaties negotiated by the bakufu and announced that it would act in accordance
with international law. Mutsuhito, who was to reign until 1912, selected a new reign title—Meiji, or Enlightened Rule—to mark the beginning of a new era in
Japanese history. To further dramatize the new order, the capital was relocated from Kyoto, where it had been situated since 794, to Tokyo (Eastern Capital),
the new name for Edo. In a move critical for the consolidation of the new regime, most daimyōs voluntarily surrendered their land and census records to the
Emperor in the abolition of the Han system, symbolizing that the land and people were under the Emperor's jurisdiction.
</item 16>

<item 17>
Pacific War
In September 1940, Japan decided to cut China's only land line to the outside world by seizing Indochina, which was controlled at the time by Vichy France.
Japanese forces broke their agreement with the Vichy administration and fighting broke out, ending in a Japanese victory. On 27 September Japan signed a
military alliance with Germany and Italy, becoming one of the three Axis Powers. In practice, there was little coordination between Japan and Germany until
1944, by which time the U.S. was deciphering their secret diplomatic correspondence.
</item 17>

<item 18>
Le pillole di Ercole
When "Le pillole di Ercole" was first released in Italy in 1960 the Committee for the Theatrical Review of the Italian Ministry of Cultural Heritage and
Activities rated it as VM16: not suitable for children under 16. In addition, the committee imposed the modification of the following scenes: 1) the scene in
which Manfredi and Koscina hug each other on the bed will be shortened; 2) the scene in which Manfredi makes a house call to Valerie (reel 4); 3) the lines in
which De Sica says "...I know, when I am with a woman..." until "...a hay barn" must be deleted. Document N° 32710 signed on 3 September 1960 by Minister Renzo
Helfer.
</item 18>

<item 19>
Events leading to the attack on Pearl Harbor
Beginning in 1938, the U.S. adopted a succession of increasingly restrictive trade restrictions with Japan. This included terminating its 1911 commercial treaty
with Japan in 1939, further tightened by the Export Control Act of 1940. These efforts failed to deter Japan from continuing its war in China, or from signing
the Tripartite Pact in 1940 with Nazi Germany and Fascist Italy, officially forming the Axis Powers.
</item 19>

<item 20>
Great power
Over time, the relative power of these five nations fluctuated, which by the dawn of the 20th century had served to create an entirely different balance of
power. Some, such as the United Kingdom and Prussia (as the founder of the newly formed German state), experienced continued economic growth and political
power. Others, such as Russia and Austria-Hungary, stagnated. At the same time, other states were emerging and expanding in power, largely through the process
of industrialization. These countries seeking to attain great power status were: Italy after the Risorgimento, Japan after the Meiji Restoration, and the United
States after its civil war. By the dawn of the 20th century, the balance of world power had changed substantially since the Congress of Vienna. The Eight-Nation
Alliance was a belligerent alliance of eight nations against the Boxer Rebellion in China. It formed in 1900 and consisted of the five Congress powers plus
Italy, Japan, and the United States, representing the great powers at the beginning of 20th century.
</item 20>
=== END ITEM id=c970325f05c65d89 ===

=== ITEM id=4025198f5744e552 ===
Gold sentences and facts:
Sentence 0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 0.0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam.
  Fact 0.1: South Central Coast consists of the independent municipality of Đà Nẵng and seven other provinces.
  Fact 0.2: Ninh Thuận and Bình Thuận are the two southern provinces of South Central Coast.
  Fact 0.3: Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.
  Fact 0.4: The Paracel Islands (Hoàng Sa District) are part of South Central Coast.
  Fact 0.5: The Spratly Islands (Trường Sa District) are part of South Central Coast.
Sentence 1: Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
  Fact 1.0: Bon 'John' Phan was born October 10, 1974 in Da Nang, Vietnam.
  Fact 1.1: Bon Phan is a Vietnamese-American professional poker player.
  Fact 1.2: Bon Phan is based in Stockton, California.
  Fact 1.3: Bon Phan is a two time World Series of Poker bracelet winner.
  Fact 1.4: Bon Phan is a winner of the World Poker Tour Championships.
  Fact 1.5: Bon Phan is a four time final tablist of the World Poker Tour Championships.
Sentence 2: Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
  Fact 2.0: Lâm Đồng is a province located in the Central Highlands region of Vietnam.
  Fact 2.1: Lâm Đồng's capital is Da Lat.
  Fact 2.2: Lâm Đồng borders Khánh Hòa Province to the east.
  Fact 2.3: Lâm Đồng borders Ninh Thuận Province to the east.
  Fact 2.4: Lâm Đồng borders Đồng Nai Province to the southwest.
  Fact 2.5: Lâm Đồng borders Bình Thuận Province to the southeast.
  Fact 2.6: Lâm Đồng borders Đắk Lắk Province to the north.
  Fact 2.7: Lâm Đồng borders Đắk Nông Province to the northwest.
  Fact 2.8: Lâm Đồng is the only Central Highlands province which does not share its western border with Cambodia.

Retrieved items:
<item 1>
A Lưới District
A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau
Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area
of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for
courier flights.
</item 1>

<item 2>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 2>

<item 3>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 3>

<item 4>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 4>

<item 5>
Mueang Phan
Mueang Phan () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 19,326 people.
The "tambon" contains 25 villages.
</item 5>

<item 6>
Lâm Thao District
Lâm Thao is a rural district of Phú Thọ Province in the Northeast region of Vietnam. As of 2003 the district had a population of 106,610. The district covers an
area of 115 km². The district capital lies at Lâm Thao.
</item 6>

<item 7>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 7>

<item 8>
Phú Lương (mountain)
Phu Luong is a mountain in Vietnam. It has an elevation of above sea level. With a topographic prominence of it is the fourth most prominent peak in Indochina
(comprising Vietnam, Laos, and Cambodia). Phu Luong is located within the Sơn La Province of Vietnam.
</item 8>

<item 9>
John Phan
Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time
World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
</item 9>

<item 10>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 10>

<item 11>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 11>

<item 12>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 12>

<item 13>
Ban Nampo
Ban Nampo is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of the Nam Song River. The
Nam Po River flows into the Nam Song to the south. To the north is the village of Pak Pok.
</item 13>

<item 14>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 14>

<item 15>
Muang Kham, Chiang Rai
Muang Kham () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 8837 people. The
"tambon" contains 17 villages.
</item 15>

<item 16>
An Phú District
An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into
Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
</item 16>

<item 17>
Sa Thầy District
Sa Thầy is a rural district of Kon Tum Province in the Central Highlands region of Vietnam. This is a very mountainous district, with many hydro electric dam
projects located along the major rivers. The district has one of the lowest population densities in Vietnam. As of 2003 the district had a population of 29,605.
The district covers an area of 2,412 km². The district capital lies at Sa Thầy.
</item 17>

<item 18>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 18>

<item 19>
Phù Yên District
Phú Yên is a rural district of Sơn La Province in the Northwest region of Vietnam. As of 2003, the district had a population of 103,459. The district covers an
area of 1,227 km². The district capital lies at Phú Yên.
</item 19>

<item 20>
A Doi
A Doi is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 20>
=== END ITEM id=4025198f5744e552 ===
