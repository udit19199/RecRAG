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

=== ITEM id=3fc740ed134ecac1 ===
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
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 1>

<item 2>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted,
tells the story of how Ted Mosby met The Mother. Tracy McConnell appears in 8 episodes from`` Lucky Penny'' to ``The Time Travelers ''as an unseen character;
she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin Milioti.
</item 2>

<item 3>
Katharine Smith Salisbury
Katharine Smith Salisbury (July 8, 1813 – February 1, 1900) was a sister to Joseph Smith and an early convert in the Latter Day Saint movement.
</item 3>

<item 4>
History of The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints traces its origins to western New York, where Joseph Smith, founder of the Latter Day Saint movement, was
raised. Joseph Smith gained a small following in the late 1820s as he was dictating the Book of Mormon, which he said was a translation of words found on a set
of ``golden plates ''that had been buried near his home in western New York by an indigenous American prophet. On April 6, 1830, in western New York, Smith
organized the religion's first legal church entity, the Church of Christ. The church rapidly gained a following, who viewed Smith as their prophet. The main
body of the church moved first to Kirtland, Ohio in the early 1830s, then to Missouri in 1838, where the 1838 Mormon War with other Missouri settlers ensued,
culminating in adherents being expelled from the state under Missouri Executive Order 44 signed by the governor of Missouri. After Missouri, Smith built the
city of Nauvoo, Illinois, near which Smith was killed.
</item 4>

<item 5>
The Mother (How I Met Your Mother)
Tracy McConnell (colloquial: ``The Mother '') is the title character from the CBS television sitcom How I Met Your Mother. The show, narrated by Future Ted (Bob
Saget), tells the story of how Ted Mosby (Josh Radnor) met The Mother. Tracy McConnell appears in eight episodes, from`` Lucky Penny'' to ``The Time Travelers
'', as an unseen character; she was first seen fully in`` Something New'' and was promoted to a main character in season 9. The Mother is played by Cristin
Milioti.
</item 5>

<item 6>
Joseph Smith
Joseph Smith Jr. (December 23, 1805 -- June 27, 1844) was an American religious leader and founder of Mormonism and the Latter Day Saint movement. When he was
twenty - four, Smith published the Book of Mormon. By the time of his death fourteen years later, he had attracted tens of thousands of followers and founded a
religious culture that continues to the present.
</item 6>

<item 7>
The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints (known as the LDS Church or, informally, the Mormon Church) is a Christian restorationist church that is
considered by its members to be the restoration of the original church founded by Jesus Christ. The church is headquartered in Salt Lake City, Utah, and has
established congregations and built temples worldwide. According to the church, it has over 70,000 missionaries and a membership of nearly 16 million. It is
ranked by the National Council of Churches as the fourth - largest Christian denomination in the United States. It is the largest denomination in the Latter Day
Saint movement founded by Joseph Smith during the period of religious revival known as the Second Great Awakening.
</item 7>

<item 8>
Mitt Romney
Willard Mitt Romney was born on March 12, 1947, at Harper University Hospital in Detroit, Michigan, one of four children born to automobile executive George W.
Romney (1907–1995) and homemaker Lenore Romney (née LaFount; 1908–1998). His mother was a native of Logan, Utah, and his father was born to American parents in
a Mormon colony in Chihuahua, Mexico. Of primarily English descent, he also has Scottish and German ancestry. A fifth-generation member of the LDS Church, he is
a great-grandson of Miles Park Romney and a great-great-grandson of Miles Romney, who converted to the faith in its first decade. Another
great-great-grandfather, Parley P. Pratt, helped lead the early church.
</item 8>

<item 9>
Brigham Young University
One of the characteristics of BYU most often pointed out is its reputation for emphasizing a "marriage culture". Members of The Church of Jesus Christ of
Latter-day Saints highly value marriage and family, especially marriage within the faith. Approximately 51 percent of the graduates in BYU's class of 2005 were
married. This is compared to a national marriage average among college graduates of 11 percent. BYU students on average marry at the age of 22, according to a
2005 study, while the national average age is 25 years for men and 27 years for women.
</item 9>

<item 10>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 10>

<item 11>
History of Joseph Smith by His Mother
History of Joseph Smith by His Mother is a biography of Joseph Smith, founder of the Latter Day Saint movement, according to his mother, Lucy Mack Smith. It was
originally titled Biographical Sketches of Joseph Smith, the Prophet, and His Progenitors for Many Generations and was published by Orson Pratt in Liverpool in
1853.
</item 11>

<item 12>
Camille Fronk Olson
Camille Fronk Olson is the Chair of Brigham Young University's (BYU) Department of Ancient Scripture in its college of religion, and a scholar who has written
multiple books on the role of women in the scriptures. She has also spoken widely in various forums on LDS beliefs especially as they relate to women.
</item 12>

<item 13>
History of The Church of Jesus Christ of Latter-day Saints
After Smith's death, a succession crisis ensued, and the majority voted to accept the Quorum of the Twelve, led by Brigham Young, as the church's leading body.
</item 13>

<item 14>
Mary, mother of Jesus
Some titles have a Biblical basis, for instance the title Queen Mother has been given to Mary since she was the mother of Jesus, who was sometimes referred to
as the "King of Kings" due to his lineage of King David. The biblical basis for the term Queen can be seen in the Gospel of Luke 1:32 and the Book of Isaiah
9:6, and Queen Mother from 1 Kings 2:19-20 and Jeremiah 13:18-19. Other titles have arisen from reported miracles, special appeals or occasions for calling on
Mary, e.g., Our Lady of Good Counsel, Our Lady of Navigators or Our Lady of Ransom who protects captives.
</item 14>

<item 15>
Golden plates
According to Latter Day Saint belief, the golden plates (also called the gold plates or in some 19th - century literature, the golden bible) are the source from
which Joseph Smith said he translated the Book of Mormon, a sacred text of the faith. Some witnesses described the plates as weighing from 30 to 60 pounds (14
to 27 kg), being golden in color, and being composed of thin metallic pages engraved on both sides and bound with three D - shaped rings.
</item 15>

<item 16>
Mormonism
Mormonism is the predominant religious tradition of the Latter Day Saint movement of Restorationist Christianity. Joseph Smith founded the movement in Western
New York in the 1820s. During the 1830s and 1840s, it distinguished itself from traditional Protestantism. Mormonism represents the faith taught by Smith in the
1840s. After he was killed in 1844, most Mormons followed Brigham Young on his westward journey to the area that became the Utah Territory, calling themselves
The Church of Jesus Christ of Latter - day Saints (LDS Church). Other sects include Mormon fundamentalism, which seeks to maintain practices and doctrines such
as polygamy, and various other small independent denominations. The second - largest Latter Day Saint denomination, the Reorganized Church of Jesus Christ of
Latter - day Saints, since 2001 called the Community of Christ, does not describe itself as ``Mormon '', but instead follows a Trinitarian Christian
restorationist theology, and also considers itself Restorationist in terms of Latter Day Saint doctrine.
</item 16>

<item 17>
Mary, mother of Jesus
Ephesus is a cultic centre of Mary, the site of the first Church dedicated to her and the rumoured place of her death. Ephesus was previously a centre for
worship of Artemis a virgin goddess. The Temple of Artemis at Ephesus being regarded as one of the Seven Wonders of the Ancient World The cult of Mary was
furthered by Queen Theodora in the 6th Century. According to William E. Phipps, in the book Survivals of Roman Religion "Gordon Laing argues convincingly that
the worship of Artemis as both virgin and mother at the grand Ephesian temple contributed to the veneration of Mary."
</item 17>

<item 18>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 18>

<item 19>
Thompsonville, Kansas
Thompsonville is an unincorporated community in Jefferson County, Kansas, United States. It was established in 1851 by a group of Mormon settlers who refused to
follow the main group led by Brigham Young into the Salt Lake Valley of Utah. Among those settlers was Emily Trask Cutler, one of the plural wives of Heber C.
Kimball, counselor to Young and daughter of John Alpheus Cutler, who founded the Cutlerite sect at Manti, Iowa while en route with the main body to the Salt
Lake Valley.
</item 19>

<item 20>
Mary, mother of Jesus
The Virgin birth of Jesus was an almost universally held belief among Christians from the 2nd until the 19th century. It is included in the two most widely used
Christian creeds, which state that Jesus "was incarnate of the Holy Spirit and the Virgin Mary" (the Nicene Creed in what is now its familiar form) and the
Apostles' Creed. The Gospel of Matthew describes Mary as a virgin who fulfilled the prophecy of Isaiah 7:14, mistranslating the Hebrew word alma ("young woman")
in Isaiah 7:14 as "virgin", though.[citation needed] The authors of the Gospels of Matthew and Luke consider Jesus' conception not the result of intercourse and
assert that Mary had "no relations with man" before Jesus' birth.[Mt 1:18] [Mt 1:25] [Lk 1:34] This alludes to the belief that Mary conceived Jesus through the
action of God the Holy Spirit, and not through intercourse with Joseph or anyone else.
</item 20>
=== END ITEM id=3fc740ed134ecac1 ===
