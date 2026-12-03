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

=== ITEM id=0559bce9bb0208b0 ===
Gold sentences and facts:
Sentence 0: History of Joseph Smith by His Mother is a biography of Joseph Smith, founder of the Latter Day Saint movement, according to his mother, Lucy Mack Smith. It was originally titled Biographical Sketches of Joseph Smith, the Prophet, and His Progenitors for Many Generations and was published by Orson Pratt in Liverpool in 1853.
  Fact 0.0: History of Joseph Smith by His Mother is a biography of Joseph Smith, founder of the Latter Day Saint movement.
  Fact 0.1: History of Joseph Smith by His Mother is told according to Joseph Smith's mother, Lucy Mack Smith.
  Fact 0.2: History of Joseph Smith by His Mother was originally titled Biographical Sketches of Joseph Smith, the Prophet, and His Progenitors for Many Generations.
  Fact 0.3: History of Joseph Smith by His Mother was published by Orson Pratt.
  Fact 0.4: History of Joseph Smith by His Mother was published in Liverpool in 1853.
Sentence 1: Mormonism is the predominant religious tradition of the Latter Day Saint movement of Restorationist Christianity. Joseph Smith founded the movement in Western New York in the 1820s. During the 1830s and 1840s, it distinguished itself from traditional Protestantism. Mormonism represents the faith taught by Smith in the 1840s. After he was killed in 1844, most Mormons followed Brigham Young on his westward journey to the area that became the Utah Territory, calling themselves The Church of Jesus Christ of Latter - day Saints (LDS Church). Other sects include Mormon fundamentalism, which seeks to maintain practices and doctrines such as polygamy, and various other small independent denominations. The second - largest Latter Day Saint denomination, the Reorganized Church of Jesus Christ of Latter - day Saints, since 2001 called the Community of Christ, does not describe itself as ``Mormon '', but instead follows a Trinitarian Christian restorationist theology, and also considers itself Restorationist in terms of Latter Day Saint doctrine.
  Fact 1.0: Mormonism is the predominant religious tradition of the Latter Day Saint movement of Restorationist Christianity.
  Fact 1.1: Joseph Smith founded the Latter Day Saint movement in Western New York in the 1820s.
  Fact 1.2: During the 1830s and 1840s, the movement distinguished itself from traditional Protestantism.
  Fact 1.3: Mormonism represents the faith taught by Smith in the 1840s.
  Fact 1.4: After Smith was killed in 1844, most Mormons followed Brigham Young on his westward journey to the area that became the Utah Territory.
  Fact 1.5: Mormons called themselves The Church of Jesus Christ of Latter-day Saints (LDS Church).
  Fact 1.6: Other sects include Mormon fundamentalism, which seeks to maintain practices and doctrines such as polygamy.
  Fact 1.7: Other sects include various other small independent denominations.
  Fact 1.8: The Reorganized Church of Jesus Christ of Latter-day Saints is the second-largest Latter Day Saint denomination.
  Fact 1.9: The Reorganized Church of Jesus Christ of Latter-day Saints has been called the Community of Christ since 2001.
  Fact 1.10: The Reorganized Church does not describe itself as 'Mormon'.
  Fact 1.11: The Reorganized Church follows a Trinitarian Christian restorationist theology.
  Fact 1.12: The Reorganized Church considers itself Restorationist in terms of Latter Day Saint doctrine.

Retrieved items:
<item 1>
Mary, mother of Jesus
Ephesus is a cultic centre of Mary, the site of the first Church dedicated to her and the rumoured place of her death. Ephesus was previously a centre for
worship of Artemis a virgin goddess. The Temple of Artemis at Ephesus being regarded as one of the Seven Wonders of the Ancient World The cult of Mary was
furthered by Queen Theodora in the 6th Century. According to William E. Phipps, in the book Survivals of Roman Religion "Gordon Laing argues convincingly that
the worship of Artemis as both virgin and mother at the grand Ephesian temple contributed to the veneration of Mary."
</item 1>

<item 2>
Mary, mother of Jesus
Mary's special position within God's purpose of salvation as "God-bearer" (Theotokos) is recognised in a number of ways by some Anglican Christians. All the
member churches of the Anglican Communion affirm in the historic creeds that Jesus was born of the Virgin Mary, and celebrates the feast days of the
Presentation of Christ in the Temple. This feast is called in older prayer books the Purification of the Blessed Virgin Mary on February 2. The Annunciation of
our Lord to the Blessed Virgin on March 25 was from before the time of Bede until the 18th century New Year's Day in England. The Annunciation is called the
"Annunciation of our Lady" in the 1662 Book of Common Prayer. Anglicans also celebrate in the Visitation of the Blessed Virgin on 31 May, though in some
provinces the traditional date of July 2 is kept. The feast of the St. Mary the Virgin is observed on the traditional day of the Assumption, August 15. The
Nativity of the Blessed Virgin is kept on September 8.
</item 2>

<item 3>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 3>

<item 4>
William W. Blair
Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint
movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
</item 4>

<item 5>
Genoveva Torres Morales
Saint Genoveva Torres Morales (3 January 1870 – 5 January 1956) was a Spanish Roman Catholic nun who established her own congregation known as the Daughters of
the Sacred Heart of Jesus and of the Holy Angels. She wanted her new congregation to focus on the care of all women. During her life and after her death, she
was referred to as an "Angel of Solitude".
</item 5>

<item 6>
The Mother (How I Met Your Mother)
The story of how Ted met The Mother is the framing device behind the series; many facts about her are revealed throughout the series, including the fact that
Ted once unwittingly owned her umbrella before accidentally leaving it behind in her apartment. Ted and The Mother meet at the Farhampton train station
following Barney Stinson and Robin Scherbatsky's wedding; this scene is shown in ``Last Forever '', the series finale. The Mother's death from an unspecified
terminal illness in 2024, also revealed in the series finale, received a mixed reaction from fans.
</item 6>

<item 7>
Wife of Manoah
The wife of Manoah is an unnamed figure the Book of Judges. She is introduced in Judges 13:2 as barren woman. The angel of the Lord appears to her and tells her
she will have a son. She later gives birth to Samson.
</item 7>

<item 8>
Thompsonville, Kansas
Thompsonville is an unincorporated community in Jefferson County, Kansas, United States. It was established in 1851 by a group of Mormon settlers who refused to
follow the main group led by Brigham Young into the Salt Lake Valley of Utah. Among those settlers was Emily Trask Cutler, one of the plural wives of Heber C.
Kimball, counselor to Young and daughter of John Alpheus Cutler, who founded the Cutlerite sect at Manti, Iowa while en route with the main body to the Salt
Lake Valley.
</item 8>

<item 9>
History of Joseph Smith by His Mother
History of Joseph Smith by His Mother is a biography of Joseph Smith, founder of the Latter Day Saint movement, according to his mother, Lucy Mack Smith. It was
originally titled Biographical Sketches of Joseph Smith, the Prophet, and His Progenitors for Many Generations and was published by Orson Pratt in Liverpool in
1853.
</item 9>

<item 10>
Mitt Romney
Willard Mitt Romney was born on March 12, 1947, at Harper University Hospital in Detroit, Michigan, one of four children born to automobile executive George W.
Romney (1907–1995) and homemaker Lenore Romney (née LaFount; 1908–1998). His mother was a native of Logan, Utah, and his father was born to American parents in
a Mormon colony in Chihuahua, Mexico. Of primarily English descent, he also has Scottish and German ancestry. A fifth-generation member of the LDS Church, he is
a great-grandson of Miles Park Romney and a great-great-grandson of Miles Romney, who converted to the faith in its first decade. Another
great-great-grandfather, Parley P. Pratt, helped lead the early church.
</item 10>

<item 11>
Florence Meyer
She was born in New York City, the eldest daughter of Eugene Meyer (1875–1959), future publisher of the Washington Post, and Agnes Elizabeth (Ernst) Meyer
(1887–1970). Her younger sister was the future Washington Post publisher Katharine Graham. Her father was Jewish and her mother was Lutheran, from a family of
German descent. Along with her four siblings, she was baptized as a Lutheran but attended an Episcopal church.
</item 11>

<item 12>
Mary, mother of Jesus
Mary is also depicted as being present among the women at the crucifixion during the crucifixion standing near "the disciple whom Jesus loved" along with Mary
of Clopas and Mary Magdalene,[Jn 19:25-26] to which list Matthew 27:56 adds "the mother of the sons of Zebedee", presumably the Salome mentioned in Mark 15:40.
This representation is called a Stabat Mater. While not recorded in the Gospel accounts, Mary cradling the dead body of her son is a common motif in art, called
a "pietà" or "pity".
</item 12>

<item 13>
Mildgyth
Saint Mildgyth (or Mildgytha) () (died 676) was the youngest daughter of Merewalh, king of Mercia and Saint Eormenburh. She was the youngest sister of Saint
Mildburh of Wenlock and Saint Mildrith. The three sisters have been likened to the three theological virtues: Mildburh to faith, Mildgyth to hope, and Mildrith
to charity.
</item 13>

<item 14>
Sarah
Sarah or Sara is a matriarch in the Hebrew Bible, who is the wife of Abraham and the mother of Isaac. She is described once as Abraham's sister, and another
time as his half -- sister, each in a context where Abraham is dealing with a ruler whom Abraham fears will take her.
</item 14>

<item 15>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 15>

<item 16>
Brigham Young University
One of the characteristics of BYU most often pointed out is its reputation for emphasizing a "marriage culture". Members of The Church of Jesus Christ of
Latter-day Saints highly value marriage and family, especially marriage within the faith. Approximately 51 percent of the graduates in BYU's class of 2005 were
married. This is compared to a national marriage average among college graduates of 11 percent. BYU students on average marry at the age of 22, according to a
2005 study, while the national average age is 25 years for men and 27 years for women.
</item 16>

<item 17>
History of The Church of Jesus Christ of Latter-day Saints
After Smith's death, a succession crisis ensued, and the majority voted to accept the Quorum of the Twelve, led by Brigham Young, as the church's leading body.
</item 17>

<item 18>
The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints (known as the LDS Church or, informally, the Mormon Church) is a Christian restorationist church that is
considered by its members to be the restoration of the original church founded by Jesus Christ. The church is headquartered in Salt Lake City, Utah, and has
established congregations and built temples worldwide. According to the church, it has over 70,000 missionaries and a membership of nearly 16 million. It is
ranked by the National Council of Churches as the fourth - largest Christian denomination in the United States. It is the largest denomination in the Latter Day
Saint movement founded by Joseph Smith during the period of religious revival known as the Second Great Awakening.
</item 18>

<item 19>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 19>

<item 20>
Mary, mother of Jesus
Some titles have a Biblical basis, for instance the title Queen Mother has been given to Mary since she was the mother of Jesus, who was sometimes referred to
as the "King of Kings" due to his lineage of King David. The biblical basis for the term Queen can be seen in the Gospel of Luke 1:32 and the Book of Isaiah
9:6, and Queen Mother from 1 Kings 2:19-20 and Jeremiah 13:18-19. Other titles have arisen from reported miracles, special appeals or occasions for calling on
Mary, e.g., Our Lady of Good Counsel, Our Lady of Navigators or Our Lady of Ransom who protects captives.
</item 20>

<item 21>
History of The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints traces its origins to western New York, where Joseph Smith, founder of the Latter Day Saint movement, was
raised. Joseph Smith gained a small following in the late 1820s as he was dictating the Book of Mormon, which he said was a translation of words found on a set
of ``golden plates ''that had been buried near his home in western New York by an indigenous American prophet. On April 6, 1830, in western New York, Smith
organized the religion's first legal church entity, the Church of Christ. The church rapidly gained a following, who viewed Smith as their prophet. The main
body of the church moved first to Kirtland, Ohio in the early 1830s, then to Missouri in 1838, where the 1838 Mormon War with other Missouri settlers ensued,
culminating in adherents being expelled from the state under Missouri Executive Order 44 signed by the governor of Missouri. After Missouri, Smith built the
city of Nauvoo, Illinois, near which Smith was killed.
</item 21>

<item 22>
Brigham Young University
10 nationally for students who go on to medical school. BYU is designated as a research university with high research activity by the Carnegie Foundation for
the Advancement of Teaching.]] Forbes Magazine ranked it as the No. 1 "Top University to Work For in 2014" and as the best college in Utah.
</item 22>

<item 23>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 23>

<item 24>
Mary, mother of Jesus
The Virgin birth of Jesus was an almost universally held belief among Christians from the 2nd until the 19th century. It is included in the two most widely used
Christian creeds, which state that Jesus "was incarnate of the Holy Spirit and the Virgin Mary" (the Nicene Creed in what is now its familiar form) and the
Apostles' Creed. The Gospel of Matthew describes Mary as a virgin who fulfilled the prophecy of Isaiah 7:14, mistranslating the Hebrew word alma ("young woman")
in Isaiah 7:14 as "virgin", though.[citation needed] The authors of the Gospels of Matthew and Luke consider Jesus' conception not the result of intercourse and
assert that Mary had "no relations with man" before Jesus' birth.[Mt 1:18] [Mt 1:25] [Lk 1:34] This alludes to the belief that Mary conceived Jesus through the
action of God the Holy Spirit, and not through intercourse with Joseph or anyone else.
</item 24>

<item 25>
Mormonism
Mormonism is the predominant religious tradition of the Latter Day Saint movement of Restorationist Christianity. Joseph Smith founded the movement in Western
New York in the 1820s. During the 1830s and 1840s, it distinguished itself from traditional Protestantism. Mormonism represents the faith taught by Smith in the
1840s. After he was killed in 1844, most Mormons followed Brigham Young on his westward journey to the area that became the Utah Territory, calling themselves
The Church of Jesus Christ of Latter - day Saints (LDS Church). Other sects include Mormon fundamentalism, which seeks to maintain practices and doctrines such
as polygamy, and various other small independent denominations. The second - largest Latter Day Saint denomination, the Reorganized Church of Jesus Christ of
Latter - day Saints, since 2001 called the Community of Christ, does not describe itself as ``Mormon '', but instead follows a Trinitarian Christian
restorationist theology, and also considers itself Restorationist in terms of Latter Day Saint doctrine.
</item 25>

<item 26>
Ko Yong-hui
Ko Yong-hui (; 26 June 1952 – 13 August 2004), also spelled Ko Young-hee, was the North Korean supreme leader Kim Jong-il's consort and the mother of North
Korea's current leader, Kim Jong-un. Within North Korea she is only referred to by titles, such as "The Respected Mother who is the Most Faithful and Loyal
'Subject' to the Dear Leader Comrade Supreme Commander", "The Mother of Pyongyang", and "The Mother of Great Songun Korea."
</item 26>

<item 27>
Camille Fronk Olson
Camille Fronk Olson is the Chair of Brigham Young University's (BYU) Department of Ancient Scripture in its college of religion, and a scholar who has written
multiple books on the role of women in the scriptures. She has also spoken widely in various forums on LDS beliefs especially as they relate to women.
</item 27>

<item 28>
Mildburh
Mildburh was a daughter of Merewalh, King of the Mercian sub-kingdom of Magonsaete, and Domne Eafe. She was the older sister of Saint Mildrith and Saint
Mildgytha. The three sisters have been likened to the three theological virtues: Milburh to faith, Mildgytha to hope, and Mildrith to charity.
</item 28>

<item 29>
Margaret Knox
Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17
years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
</item 29>

<item 30>
Lot's wife
In the Bible, Lot's wife is a figure first mentioned in Genesis 19. The Book of Genesis describes how she became a pillar of salt after she looked back at
Sodom. She is called ``Ado ''or`` Edith'' in some Jewish traditions, but is not named in the Bible. She is also referred to in the deuterocanonical books at
Wisdom 10: 7 and the New Testament at Luke 17: 32. Islamic accounts also talk about the wife of Prophet Lut (Lot) when mentioning 'People of Lut'.
</item 30>

<item 31>
Rosa Maltoni
Rosa Maltoni (married Mussolini; 22 April 1858 - 19 February 1905) was the mother of Italian Fascist founder and leader Benito Mussolini. Maltoni was a Catholic
schoolteacher who married Alessandro Mussolini. After Benito, Rosa had three more children, Arnaldo, Laura, and Edvige. She died of meningitis in 1905.
</item 31>

<item 32>
Mary, mother of Jesus
In the 19th century, a house near Ephesus in Turkey was found, based on the visions of Anne Catherine Emmerich, an Augustinian nun in Germany. It has since been
visited as the House of the Virgin Mary by Roman Catholic pilgrims who consider it the place where Mary lived until her assumption. The Gospel of John states
that Mary went to live with the Disciple whom Jesus loved,[Jn 19:27] identified as John the Evangelist.[citation needed] Irenaeus and Eusebius of Caesarea wrote
in their histories that John later went to Ephesus, which may provide the basis for the early belief that Mary also lived in Ephesus with John.
</item 32>

<item 33>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted,
tells the story of how Ted Mosby met The Mother. Tracy McConnell appears in 8 episodes from`` Lucky Penny'' to ``The Time Travelers ''as an unseen character;
she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin Milioti.
</item 33>

<item 34>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 34>

<item 35>
Golden plates
According to Latter Day Saint belief, the golden plates (also called the gold plates or in some 19th - century literature, the golden bible) are the source from
which Joseph Smith said he translated the Book of Mormon, a sacred text of the faith. Some witnesses described the plates as weighing from 30 to 60 pounds (14
to 27 kg), being golden in color, and being composed of thin metallic pages engraved on both sides and bound with three D - shaped rings.
</item 35>

<item 36>
Brigham Young University
The main campus in Provo, Utah, United States sits on approximately 560 acres (2.3 km2) nestled at the base of the Wasatch Mountains and includes 295 buildings.
The buildings feature a wide variety of architectural styles, each building being built in the style of its time. The grass, trees, and flower beds on BYU's
campus are impeccably maintained. Furthermore, views of the Wasatch Mountains, (including Mount Timpanogos) can be seen from the campus. BYU's Harold B. Lee
Library (also known as "HBLL"), which The Princeton Review ranked as the No. 1 "Great College Library" in 2004, has approximately 8½ million items in its
collections, contains 98 miles (158 km) of shelving, and can seat 4,600 people. The Spencer W. Kimball Tower, shortened to SWKT and pronounced Swicket by many
students, is home to several of the university's departments and programs and is the tallest building in Provo, Utah.
</item 36>

<item 37>
Alma mater
Before its current usage, alma mater was an honorific title for various Latin mother goddesses, especially Ceres or Cybele, and later in Catholicism for the
Virgin Mary. It entered academic usage when the University of Bologna adopted the motto Alma Mater Studiorum ("nurturing mother of studies"), which describes
its heritage as the oldest operating university in the Western world. It is related to alumnus, a term used for a university graduate that literally means a
"nursling" or "one who is nourished".
</item 37>

<item 38>
Dione (mythology)
Dione (; "Dios" "She-Zeus" or "dios" "divine one") is the name of four women in ancient Greek mythology, and one in the Phoenician religion described in the
"Sanchuniathon". "Dione" is translated as "Goddess", and given the same etymological derivation as the names "Zeus", "Diana", et al. Very little information
exists about these nymphs or goddesses, although at least one is described as beautiful and is sometimes associated with water or the sea. Perhaps this same one
was worshiped as a mother goddess who presided over the oracle at Dodona, Greece and was called the mother of Aphrodite.
</item 38>

<item 39>
Annette Richardson Dinwoodey
Annette Richardson Dinwoodey (February 17, 1906 – January 21, 2007) was an American radio singer and centenarian. She sang with the Mormon Tabernacle Choir from
1971 to 1973. She was a contralto.
</item 39>

<item 40>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 40>

<item 41>
Joseph Smith
Joseph Smith Jr. (December 23, 1805 -- June 27, 1844) was an American religious leader and founder of Mormonism and the Latter Day Saint movement. When he was
twenty - four, Smith published the Book of Mormon. By the time of his death fourteen years later, he had attracted tens of thousands of followers and founded a
religious culture that continues to the present.
</item 41>

<item 42>
Margo Burns
Margo Burns is a historian (A.B., Mount Holyoke College, 1980, M.A., University of New Hampshire, 1991) specializing in the Salem witch trials and related
events, especially those in North Andover. She is an Associate Editor and Project Manager of the book "Records of the Salem Witch-Hunt" (Bernard Rosenthal,
Editor, Cambridge University Press, 2009). She resides in New Hampshire.
</item 42>

<item 43>
Margaret Blair Young
Margaret Blair Young (born 1955) is an American author, filmmaker, and writing instructor who taught for thirty years at Brigham Young University.
</item 43>

<item 44>
Brigham Young University
Furthermore, BYU's Marriott Center, used as a basketball arena, can seat over 22,000 and is one of the largest on-campus arenas in the nation. Interestingly
absent on the campus of this church owned university is a campus chapel. Notwithstanding, each Sunday LDS Church services for students are conducted on campus,
but due to the large number of students attending these services, nearly all of the buildings and possible meeting spaces on campus are utilized (in addition,
many students attend services off campus in LDS chapels in the surrounding communities).
</item 44>

<item 45>
Katharine Smith Salisbury
Katharine Smith Salisbury (July 8, 1813 – February 1, 1900) was a sister to Joseph Smith and an early convert in the Latter Day Saint movement.
</item 45>

<item 46>
Iscah
Iscah ( – "Yiskāh"; ) is the daughter of Haran and the niece of Abraham in the Book of Genesis. The passage in which Iscah is mentioned is extremely brief. As a
result rabbinical scholars have developed theories to explain it, typically adopting the claim that Iscah was an alternate name for Sarah (Sarai), the wife of
Abraham, particularly that it denoted her role as a prophetess.
</item 46>

<item 47>
Minnie Cumnock Blodgett
Minnie Cumnock Blodgett (1862–1931) graduated from Vassar College in 1884, later becoming a trustee (1917–1931). She is the mother of Katharine Blodgett Hadley
(VC '20), who was also a Vassar trustee (1942–1954), and was chairman of the Board (1945–1952).
</item 47>

<item 48>
Rebecca
Rebecca appears in the Hebrew Bible as the wife of Isaac and the mother of Jacob and Esau. According to biblical tradition, Rebecca was the daughter of Bethuel
the Aramean from Paddan Aram, also called Aram - Naharaim, and sister of Laban the Aramean. She was the grand daughter of Milcah (Sarah's sister according to
Talmudic teachings) and Nahor (brother of Abraham). Rebecca and Isaac were one of the four couples that some believe are buried in the Cave of the Patriarchs,
the other three being Adam and Eve, Abraham and Sarah, and Jacob and Leah.
</item 48>

<item 49>
Mary, mother of Jesus
Orthodox Christianity includes a large number of traditions regarding the Ever Virgin Mary, the Theotokos. The Orthodox believe that she was and remained a
virgin before and after Christ's birth. The Theotokia (i.e., hymns to the Theotokos) are an essential part of the Divine Services in the Eastern Church and
their positioning within the liturgical sequence effectively places the Theotokos in the most prominent place after Christ. Within the Orthodox tradition, the
order of the saints begins with: The Theotokos, Angels, Prophets, Apostles, Fathers, Martyrs, etc. giving the Virgin Mary precedence over the angels. She is
also proclaimed as the "Lady of the Angels".
</item 49>

<item 50>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted (Bob
Saget), tells the story of how Ted Mosby (Josh Radnor) met The Mother. Tracy McConnell appears in eight episodes, from`` Lucky Penny'' to ``The Time Travelers
'', as an unseen character; she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin
Milioti.
</item 50>
=== END ITEM id=0559bce9bb0208b0 ===

=== ITEM id=b31010d2f357d202 ===
Gold sentences and facts:
Sentence 0: Darlings of the Gods is a 1989 Australian mini series about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company, where Olivier and Leigh met Peter Finch.
  Fact 0.0: Darlings of the Gods is a 1989 Australian mini series.
  Fact 0.1: Darlings of the Gods is about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company.
  Fact 0.2: In Darlings of the Gods, Olivier and Leigh met Peter Finch during the 1948 trip to Australia.
Sentence 1: Vivien Leigh (born Vivian Mary Hartley, and also known as Lady Olivier after 1947; 5 November 1913 -- 8 July 1967) was an English stage and film actress. She won two Academy Awards for Best Actress for her iconic performances as Scarlett O'Hara in Gone with the Wind (1939) and Blanche DuBois in the film version of A Streetcar Named Desire (1951), a role she had also played on stage in London's West End in 1949. She also won a Tony Award for her work in the Broadway musical version of Tovarich (1963).
  Fact 1.0: Vivien Leigh was born Vivian Mary Hartley.
  Fact 1.1: Vivien Leigh was also known as Lady Olivier after 1947.
  Fact 1.2: Vivien Leigh was born on 5 November 1913.
  Fact 1.3: Vivien Leigh died on 8 July 1967.
  Fact 1.4: Vivien Leigh was an English stage and film actress.
  Fact 1.5: Vivien Leigh won two Academy Awards for Best Actress.
  Fact 1.6: Vivien Leigh won an Academy Award for her performance as Scarlett O'Hara in Gone with the Wind (1939).
  Fact 1.7: Vivien Leigh won an Academy Award for her performance as Blanche DuBois in the film version of A Streetcar Named Desire (1951).
  Fact 1.8: Vivien Leigh played Blanche DuBois on stage in London's West End in 1949.
  Fact 1.9: Vivien Leigh won a Tony Award for her work in the Broadway musical version of Tovarich (1963).

Retrieved items:
<item 1>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 1>

<item 2>
Scarlett O'Hara
Scarlett O'Hara Scarlett O'Hara as portrayed by Vivien Leigh in the 1939 film adaptation of Gone with the Wind First appearance Gone with the Wind Created by
Margaret Mitchell Portrayed by Vivien Leigh (Gone with the Wind) Joanne Whalley (Scarlett) Information Full name Katie Scarlett O'Hara Gender Female Family
Gerald O'Hara (father, deceased) Ellen Robillard O'Hara (mother, deceased) Susan Elinor ``Suellen ''O'Hara Benteen (sister) Caroline Irene`` Carreen'' O'Hara
(sister) Gerald O'Hara Jr. (name of 3 brothers, all deceased) Spouse (s) Charles Hamilton (1st; deceased) Frank Kennedy (2nd; deceased) Rhett Butler (3rd)
Children Wade Hampton Hamilton (son with Charles) Ella Lorena Kennedy (daughter with Frank) Eugenie Victoria ``Bonnie Blue ''Butler (daughter with Rhett;
deceased) Katie Colum`` Cat'' Butler (daughter with Rhett in Scarlett) Relatives Langston Butler (father - in - law named in Scarlett;
</item 2>

<item 3>
Scarlett O'Hara
Rhett Butler, a wealthy older bachelor and a society pariah, overhears Scarlett express her love to Ashley during a barbecue at Twelve Oaks, the Wilkes' estate.
Rhett admires Scarlett's willfulness and her departure from accepted propriety as well as her beauty. He pursues Scarlett, but is aware of her impetuousness,
childish spite, and her fixation on Ashley. He assists Scarlett in defiance of proper Victorian mourning customs when her husband, Charles Hamilton, dies in a
training camp, and Rhett encourages her hoydenish behavior (by antebellum custom) in Atlanta society. Scarlett, privately chafing from the strict rules of
polite society, finds friendship with Rhett liberating.
</item 3>

<item 4>
Melanie Hamilton
Melanie Hamilton Wilkes is a fictional character first appearing in the novel "Gone with the Wind" by Margaret Mitchell. In the 1939 film she was portrayed by
Olivia de Havilland. Melanie is Scarlett O'Hara's sister-in-law and eventually her best friend.
</item 4>

<item 5>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film, adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and the
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner. It follows her romantic pursuit of
Ashley Wilkes, who is married to his cousin, Melanie Hamilton, and her subsequent marriage to Rhett Butler. The leading roles are played by Vivien Leigh
(Scarlett), Clark Gable (Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 5>

<item 6>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 6>

<item 7>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner, from her romantic pursuit of Ashley
Wilkes, who is married to his cousin, Melanie Hamilton, to her marriage to Rhett Butler. The leading roles are portrayed by Vivien Leigh (Scarlett), Clark Gable
(Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 7>

<item 8>
Ashley Wilkes
Ashley is the man with whom Scarlett O'Hara is obsessed. Gentlemanly yet indecisive, he loves Scarlett, but finds he has more in common with Melanie, his
distant cousin and later his wife. However, he is tormented by his attraction to Scarlett. Unfortunately for him and Scarlett, his failure to deal with his true
feelings for her ruins any chance she has for real happiness with Rhett Butler. Ashley is a complicated character. He is not sympathetic to the cause of the
North. However, he is n't an ardent Confederate patriot, either. What Ashley loves about the South is the serene, peaceful life that he and his dear ones know
at Twelve Oaks and similar plantations. At one point (following the war) he comments to Scarlett that ``had the war not come he would have spent his life
happily buried at Twelve Oaks. ''
</item 8>

<item 9>
Vivien Leigh
Vivien Leigh (born Vivian Mary Hartley, and also known as Lady Olivier after 1947; 5 November 1913 -- 8 July 1967) was an English stage and film actress. She
won two Academy Awards for Best Actress for her iconic performances as Scarlett O'Hara in Gone with the Wind (1939) and Blanche DuBois in the film version of A
Streetcar Named Desire (1951), a role she had also played on stage in London's West End in 1949. She also won a Tony Award for her work in the Broadway musical
version of Tovarich (1963).
</item 9>

<item 10>
Gone with the Wind (film)
Gone with the Wind Theatrical pre-release poster Directed by Victor Fleming Produced by David O. Selznick Screenplay by Sidney Howard Based on Gone with the
Wind by Margaret Mitchell Starring Clark Gable Vivien Leigh Leslie Howard Olivia de Havilland Music by Max Steiner Cinematography Ernest Haller Edited by Hal C.
Kern James E. Newcom Production companies Selznick International Pictures Metro - Goldwyn - Mayer Distributed by Loew's Inc. Release date December 15, 1939
(1939 - 12 - 15) (Atlanta premiere) Running time 221 minutes 234 -- 238 minutes (with overture, intermission, entr'acte, and exit music) Country United States
Language English Budget $3.85 million Box office > $390 million
</item 10>
=== END ITEM id=b31010d2f357d202 ===

=== ITEM id=69496e0893b7662c ===
Gold sentences and facts:
Sentence 0: The accompanying music video for "Suga Mama" was released to British music channels in April 2007. It was shot in black-and-white and was co-directed by Melina Matsoukas alongside Knowles for the B'Day Anthology Video Album, which was released the same month; "Suga Mama" was one of eight videos shot in two weeks for the video album. It begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar. She gets up and begins to pole dance. The remainder of the video presents Knowles dancing on top of a sugar cube, dancing with backing dancers whose faces are partially concealed, lying in a circle of light, and riding a mechanical bull. Knowles said she is meant to "slowly become a woman" during the video, adding "Well, a sexier woman – I'm always a woman."Knowles rehearsed the pole dancing using two ballet bars, which was when it was decided to add a pole above her head to form an arc. Though she is from Texas, she had never previously been on mechanical bull. There were no problems during warm-ups, but the man operating the bull during the video shoot programmed it to go faster, causing Knowles to fall off when she tried to perform tricks such as lifting up her foot, leaning back and turning around. To minimize the time Knowles spent on the bull, the director shot the sequence at twelve frames per second (see frame rate) and Knowles sang twice as quickly, but it wasn't until 4:00 am that they completed work.
  Fact 0.0: The music video for 'Suga Mama' was released to British music channels in April 2007.
  Fact 0.1: The 'Suga Mama' video was shot in black-and-white.
  Fact 0.2: The 'Suga Mama' video was co-directed by Melina Matsoukas alongside Knowles.
  Fact 0.3: The 'Suga Mama' video was made for the B'Day Anthology Video Album.
  Fact 0.4: The B'Day Anthology Video Album was released in April 2007.
  Fact 0.5: 'Suga Mama' was one of eight videos shot in two weeks for the B'Day Anthology Video Album.
  Fact 0.6: The 'Suga Mama' video begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar.
  Fact 0.7: In the 'Suga Mama' video, Knowles gets up and begins to pole dance.
  Fact 0.8: The rest of the 'Suga Mama' video shows Knowles dancing on top of a sugar cube.
  Fact 0.9: The rest of the 'Suga Mama' video shows Knowles dancing with backing dancers whose faces are partially concealed.
  Fact 0.10: The rest of the 'Suga Mama' video shows Knowles lying in a circle of light.
  Fact 0.11: The rest of the 'Suga Mama' video shows Knowles riding a mechanical bull.
  Fact 0.12: Knowles said she is meant to 'slowly become a woman' during the video.
  Fact 0.13: Knowles said, 'Well, a sexier woman – I'm always a woman.'
  Fact 0.14: Knowles rehearsed the pole dancing using two ballet bars.
  Fact 0.15: After rehearsing with two ballet bars, it was decided to add a pole above Knowles's head to form an arc.
  Fact 0.16: Knowles is from Texas.
  Fact 0.17: Knowles had never previously been on a mechanical bull.
  Fact 0.18: There were no problems during warm-ups on the mechanical bull.
  Fact 0.19: The man operating the bull during the video shoot programmed it to go faster.
  Fact 0.20: Knowles fell off the bull when she tried to perform tricks such as lifting up her foot, leaning back and turning around.
  Fact 0.21: To minimize the time Knowles spent on the bull, the director shot the sequence at twelve frames per second.
  Fact 0.22: Knowles sang twice as quickly to minimize the time she spent on the bull.
  Fact 0.23: The video shoot's work was not completed until 4:00 am.
Sentence 1: Live from Austin, TX is Eric Johnson's first live album, released in November 2005. The album showcases Johnson's seminal 1988 performance at "Austin City Limits". The performance includes a number of songs from "Ah Via Musicom", the album that a few years later would launch Johnson to fame as well as a pair of Jimi Hendrix covers.
  Fact 1.0: Live from Austin, TX is Eric Johnson's first live album.
  Fact 1.1: Live from Austin, TX was released in November 2005.
  Fact 1.2: Live from Austin, TX showcases Johnson's seminal 1988 performance at 'Austin City Limits'.
  Fact 1.3: The performance on Live from Austin, TX includes a number of songs from 'Ah Via Musicom'.
  Fact 1.4: 'Ah Via Musicom' was the album that a few years later would launch Johnson to fame.
  Fact 1.5: The performance on Live from Austin, TX includes a pair of Jimi Hendrix covers.
Sentence 2: The recorded history of Austin, Texas, began in the 1830s when Anglo - American settlers arrived in Central Texas. In 1837 settlers founded the village of Waterloo on the banks of the Colorado River, the first permanent settlement in the area. By 1839, Waterloo would adopt the name Austin and become the capital of the Republic of Texas.
  Fact 2.0: The recorded history of Austin, Texas, began in the 1830s when Anglo-American settlers arrived in Central Texas.
  Fact 2.1: In 1837 settlers founded the village of Waterloo on the banks of the Colorado River.
  Fact 2.2: Waterloo was the first permanent settlement in the area.
  Fact 2.3: By 1839, Waterloo adopted the name Austin.
  Fact 2.4: By 1839, Austin had become the capital of the Republic of Texas.
Sentence 3: Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain" written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
  Fact 3.0: Live And Beyond is the first live album by Eric Johnson's side-project Alien Love Child.
  Fact 3.1: Live And Beyond was recorded in 2000 in Texas.
  Fact 3.2: Live And Beyond features Chris Maresh on bass guitar.
  Fact 3.3: Live And Beyond features Bill Maddox on drums.
  Fact 3.4: Live And Beyond features guest vocals by Malford Milligan.
  Fact 3.5: Live And Beyond features one studio recorded track, 'World of Trouble'.
  Fact 3.6: The song 'Rain', written by Chris Maresh, was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.

Retrieved items:
<item 1>
Nolensville, Tennessee
Nolensville is a town in Williamson County, Tennessee. The population was 5,861 at the 2010 census. It was established in 1797 by William Nolen, a veteran of
the American Revolutionary War. Located in Middle Tennessee, it is about 22 miles southeast of Nashville, Tennessee. The town was re-incorporated in 1996.
</item 1>

<item 2>
Beyoncé
Beyoncé Giselle Knowles was born in Houston, Texas, to Celestine Ann "Tina" Knowles (née Beyincé), a hairdresser and salon owner, and Mathew Knowles, a Xerox
sales manager. Beyoncé's name is a tribute to her mother's maiden name. Beyoncé's younger sister Solange is also a singer and a former member of Destiny's
Child. Mathew is African-American, while Tina is of Louisiana Creole descent (with African, Native American, French, Cajun, and distant Irish and Spanish
ancestry). Through her mother, Beyoncé is a descendant of Acadian leader Joseph Broussard. She was raised in a Methodist household.
</item 2>

<item 3>
Live in Oklahoma 1976
Live in Oklahoma 1976 is a live album by the American Funk band Bootsy's Rubber Band. The album was released in 2001 and represents a collaborative effort
between the Funk To The Max label, based in the Netherlands, and Bootzilla Records in the U.S.. The performance was recorded while Bootsy's Rubber Band was the
support act (along with Sly and the Family Stone) for headliners Parliament-Funkadelic.
</item 3>

<item 4>
Graph query row:
work: Live And Beyond
relationship: RELATED_TO
performer: Malford Milligan
birthplace_relationship: None
birthplace: None
birth_date: None
</item 4>

<item 5>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 5>

<item 6>
Suga Mama
The accompanying music video for "Suga Mama" was released to British music channels in April 2007. It was shot in black-and-white and was co-directed by Melina
Matsoukas alongside Knowles for the B'Day Anthology Video Album, which was released the same month; "Suga Mama" was one of eight videos shot in two weeks for
the video album. It begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar. She gets up and begins to pole dance. The remainder of
the video presents Knowles dancing on top of a sugar cube, dancing with backing dancers whose faces are partially concealed, lying in a circle of light, and
riding a mechanical bull. Knowles said she is meant to "slowly become a woman" during the video, adding "Well, a sexier woman – I'm always a woman."Knowles
rehearsed the pole dancing using two ballet bars, which was when it was decided to add a pole above her head to form an arc. Though she is from Texas, she had
never previously been on mechanical bull.
</item 6>

<item 7>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 7>

<item 8>
History of Kolkata
Kolkata, formerly known as Calcutta in English, is the capital of the Indian state of West Bengal and is located in eastern India on the east bank of the River
Hooghly. The city was a colonial city developed by the British East India Company and then by the British Empire. Kolkata was the capital of the British Indian
empire until 1911 when the capital was relocated to Delhi. Kolkata grew rapidly in the 19th century to become the second city of the British Empire. This was
accompanied by the development of a culture that fused European philosophies with Indian tradition.
</item 8>

<item 9>
Beyoncé
Beyoncé Giselle Knowles - Carter (/ biːˈjɒnseɪ /; born September 4, 1981) is an American singer, songwriter, performer, and actress. Born and raised in Houston,
Texas, Beyoncé performed in various singing and dancing competitions as a child. She rose to fame in the late 1990s as lead singer of the R&B girl - group
Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best - selling girl groups in history. Their hiatus saw Beyoncé's
theatrical film debut in Austin Powers in Goldmember (2002) and the release of her debut album, Dangerously in Love (2003). The album established her as a solo
artist worldwide, debuting at number one on the US Billboard 200 chart and earning five Grammy Awards, and featured the Billboard Hot 100 number one singles
``Crazy in Love ''and`` Baby Boy''.
</item 9>

<item 10>
Beyoncé
Beyoncé Giselle Knowles-Carter (/biːˈjɒnseɪ/ bee-YON-say) (born September 4, 1981) is an American singer, songwriter, record producer and actress. Born and
raised in Houston, Texas, she performed in various singing and dancing competitions as a child, and rose to fame in the late 1990s as lead singer of R&B
girl-group Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best-selling girl groups of all time. Their hiatus saw
the release of Beyoncé's debut album, Dangerously in Love (2003), which established her as a solo artist worldwide, earned five Grammy Awards and featured the
Billboard Hot 100 number-one singles "Crazy in Love" and "Baby Boy".
</item 10>
=== END ITEM id=69496e0893b7662c ===
