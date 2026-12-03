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

=== ITEM id=05ea019e190a867a ===
Gold sentences and facts:
Sentence 0: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 0.0: Before Luther, there had been significant earlier attempts to reform the Catholic Church, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 0.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 0.2: Luther began by criticising the sale of indulgences.
  Fact 0.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 0.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 0.5: The Protestant Reformation came to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 0.6: The Protestant Reformation incorporated the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 0.7: The core motivation behind the Reformation's doctrinal changes was theological.
  Fact 0.8: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 0.9: Many other factors played a part in the Reformation, including the Western Schism, which eroded loyalty to the Papacy.
  Fact 0.10: Many other factors played a part in the Reformation, including the perceived corruption of the Roman Curia.
  Fact 0.11: Many other factors played a part in the Reformation, including the impact of humanism.
  Fact 0.12: Many other factors played a part in the Reformation, including the new learning of the Renaissance that questioned much traditional thought.
Sentence 1: Many Christians still practice their traditional cultural beliefs and rituals along with Christianity. The Catholic Church has fused some aspects of local culture into its services. For example, the singing of hymns during services has developed into a local and traditional way of singing (a repetitive call and response style) in Sesotho, the indigenous language, as well as English. In addition priests are seen dressed in local dress during services.
  Fact 1.0: Many Christians still practice their traditional cultural beliefs and rituals along with Christianity.
  Fact 1.1: The Catholic Church has fused some aspects of local culture into its services.
  Fact 1.2: The singing of hymns during services has developed into a local and traditional way of singing in Sesotho, the indigenous language.
  Fact 1.3: The singing of hymns during services is also done in English.
  Fact 1.4: The traditional local way of singing hymns is a repetitive call and response style.
  Fact 1.5: In services, priests are seen dressed in local dress.
Sentence 2: Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman, disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
  Fact 2.0: Peter Agricola was born on June 29, 1525.
  Fact 2.1: Peter Agricola died on July 5 or 7, 1585.
  Fact 2.2: Peter Agricola was a German Renaissance humanist.
  Fact 2.3: Peter Agricola was an educator.
  Fact 2.4: Peter Agricola was a classical scholar.
  Fact 2.5: Peter Agricola was a theologian.
  Fact 2.6: Peter Agricola was a diplomat and statesman.
  Fact 2.7: Peter Agricola was a disciple of Martin Luther.
  Fact 2.8: Peter Agricola was a friend and collaborator of Philipp Melanchthon.
Sentence 3: Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined" (i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin. Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%) and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
  Fact 3.0: Christianity is the predominant religion in New Zealand.
  Fact 3.1: New Zealand's society is among the most secular in the world.
  Fact 3.2: In the 2013 census, 55.0% of the New Zealand population identified with one or more religions.
  Fact 3.3: In the 2013 census, 49.0% of the New Zealand population identified as Christians.
  Fact 3.4: In the 2013 census, 41.9% of the population indicated that they had no religion.
  Fact 3.5: Roman Catholicism (12.6%) is a main Christian denomination in New Zealand, by number of adherents.
  Fact 3.6: Anglicanism (11.8%) is a main Christian denomination in New Zealand, by number of adherents.
  Fact 3.7: Presbyterianism (8.5%) is a main Christian denomination in New Zealand, by number of adherents.
  Fact 3.8: 'Christian not further defined' (people identifying as Christian but not stating a denomination) is 5.5% of the population.
  Fact 3.9: The Māori-based Ringatū and Rātana religions (1.4%) are Christian in origin.
  Fact 3.10: Immigration and demographic change in recent decades has contributed to the growth of minority religions.
  Fact 3.11: Hinduism (2.1%) is a minority religion in New Zealand.
  Fact 3.12: Buddhism (1.5%) is a minority religion in New Zealand.
  Fact 3.13: Islam (1.2%) is a minority religion in New Zealand.
  Fact 3.14: Sikhism (0.5%) is a minority religion in New Zealand.
  Fact 3.15: The Auckland Region exhibited the greatest religious diversity.

Retrieved items:
<item 1>
Religion in the United States
The Catholic Church, 68,202,492 members The Southern Baptist Convention, 16,136,044 members The United Methodist Church, 7,679,850 members The Church of Jesus
Christ of Latter - day Saints, 6,157,238 members The Church of God in Christ, 5,499,875 members
</item 1>

<item 2>
Samoa
Some Samoans are spiritual and religious, and have subtly adapted the dominant religion of Christianity to 'fit in' with fa'a Samoa and vice versa. As such,
ancient beliefs continue to co-exist side-by-side with Christianity, particularly in regard to the traditional customs and rituals of fa'a Samoa. The Samoan
culture is centred around the principle of vāfealoa'i, the relationships between people. These relationships are based on respect, or fa'aaloalo. When
Christianity was introduced in Samoa, most Samoan people converted. Currently 98% of the population identify themselves as Christian.
</item 2>

<item 3>
Presbyterianism
John Knox (1505–1572), a Scot who had spent time studying under Calvin in Geneva, returned to Scotland and urged his countrymen to reform the Church in line
with Calvinist doctrines. After a period of religious convulsion and political conflict culminating in a victory for the Protestant party at the Siege of Leith
the authority of the Church of Rome was abolished in favour of Reformation by the legislation of the Scottish Reformation Parliament in 1560. The Church was
eventually organised by Andrew Melville along Presbyterian lines to become the national Church of Scotland. King James VI and I moved the Church of Scotland
towards an episcopal form of government, and in 1637, James' successor, Charles I and William Laud, the Archbishop of Canterbury, attempted to force the Church
of Scotland to use the Book of Common Prayer. What resulted was an armed insurrection, with many Scots signing the Solemn League and Covenant. The Covenanters
would serve as the government of Scotland for nearly a decade, and would also send military support to the Parliamentarians during the English Civil War.
</item 3>

<item 4>
Plymouth
58.1% of the population described themselves in the 2011 census return as being at least nominally Christian and 0.8% as Muslim with all other religions
represented by less than 0.5% each. The portion of people without a religion is 32.9%; above the national average of 24.7%. 7.1% did not state their religious
belief. Since the 2001 Census, the number of Christians and Jews has decreased (-16% and -7% respectively), while all other religions have increased and
non-religious people have almost doubled in number.
</item 4>

<item 5>
United Church of Canada
The United Church of Canada (French: Église unie du Canada) is a mainline Reformed denomination and the largest Protestant Christian denomination in Canada, and
the largest Canadian Christian denomination after the Catholic Church. In 2011, Statistics Canada reported approximately 2 million people identifying as
adherents. The United Church was founded in 1925 as a merger of four Protestant denominations with a total combined membership of about 600,000 members: the
Methodist Church, Canada, the Congregational Union of Ontario and Quebec, two - thirds of the congregations of the Presbyterian Church in Canada, and the
Association of Local Union Churches, a movement predominantly of the Canadian Prairie provinces. The Canadian Conference of the Evangelical United Brethren
Church joined the United Church of Canada on January 1, 1968.
</item 5>

<item 6>
Eswatini
83% of the total population adheres to Christianity, making it the most common religion in Swaziland. Anglican, Protestant and indigenous African churches,
including African Zionist, constitute the majority of the Christians (40%), followed by Roman Catholicism at 20% of the population. On 18 July 2012, Ellinah
Wamukoya, was elected Anglican Bishop of Swaziland, becoming the first woman to be a bishop in Africa. 15% of the population follows traditional religions;
other non-Christian religions practised in the country include Islam (1%), the Bahá'í Faith (0.5%), and Hinduism (0.2%). There are 14 Jewish families.
</item 6>

<item 7>
Protestantism
Pentecostalism eventually spawned hundreds of new denominations, including large groups such as the Assemblies of God and the Church of God in Christ, both in
the United States and elsewhere. There are over 279 million Pentecostals worldwide, and the movement is growing in many parts of the world, especially the
global South. Since the 1960s, Pentecostalism has increasingly gained acceptance from other Christian traditions, and Pentecostal beliefs concerning Spirit
baptism and spiritual gifts have been embraced by non-Pentecostal Christians in Protestant and Catholic churches through the Charismatic Movement. Together,
Pentecostal and Charismatic Christianity numbers over 500 million adherents.
</item 7>

<item 8>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 8>

<item 9>
William W. Blair
Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint
movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
</item 9>

<item 10>
Protestantism
A noteworthy development in 20th-century Protestant Christianity was the rise of the modern Pentecostal movement. Sprung from Methodist and Wesleyan roots, it
arose out of meetings at an urban mission on Azusa Street in Los Angeles. From there it spread around the world, carried by those who experienced what they
believed to be miraculous moves of God there. These Pentecost-like manifestations have steadily been in evidence throughout the history, such as seen in the two
Great Awakenings. Pentecostalism, which in turn birthed the Charismatic movement within already established denominations, continues to be an important force in
Western Christianity.
</item 10>

<item 11>
Armenians
While the Armenian Apostolic Church remains the most prominent church in the Armenian community throughout the world, Armenians (especially in the diaspora)
subscribe to any number of other Christian denominations. These include the Armenian Catholic Church (which follows its own liturgy but recognizes the Roman
Catholic Pope), the Armenian Evangelical Church, which started as a reformation in the Mother church but later broke away, and the Armenian Brotherhood Church,
which was born in the Armenian Evangelical Church, but later broke apart from it. There are other numerous Armenian churches belonging to Protestant
denominations of all kinds.
</item 11>

<item 12>
Demographics of New Zealand
Demographics of New Zealand Population pyramid taken from the 2013 census Population 4,793,700 Density 17.9 / km (46.4 / sq mi) Growth rate 2.1% Birth rate
12.65 per 1000 pop. Death rate 6.64 per 1000 pop. Life expectancy male 79.9 years female 83.4 years Fertility rate 1.87 births per woman Infant mortality rate
3.58 per 1000 live births Net migration rate 14.72 per 1000 pop.
</item 12>

<item 13>
Presbyterianism
Presbyterian history is part of the history of Christianity, but the beginning of Presbyterianism as a distinct movement occurred during the 16th - century
Protestant Reformation. As the Catholic Church resisted the reformers, several different theological movements splintered from the Church and bore different
denominations. Presbyterianism was especially influenced by the French theologian John Calvin, who is credited with the development of Reformed theology, and
the work of John Knox, a Scotsman and a Roman Catholic Priest, who studied with Calvin in Geneva, Switzerland. He brought back Reformed teachings to Scotland.
The Presbyterian church traces its ancestry back primarily to England and Scotland. In August 1560 the Parliament of Scotland adopted the Scots Confession as
the creed of the Scottish Kingdom. In December 1560, the First Book of Discipline was published, outlining important doctrinal issues but also establishing
regulations for church government, including the creation of ten ecclesiastical districts with appointed superintendents which later became known as
presbyteries.
</item 13>

<item 14>
Switzerland
Christianity is the predominant religion of Switzerland (about 71% of resident population and 75% of Swiss citizens), divided between the Catholic Church
(38.21% of the population), the Swiss Reformed Church (26.93%), further Protestant churches (2.89%) and other Christian denominations (2.79%). There has been a
recent rise in Evangelicalism. Immigration has brought Islam (4.95%) and Eastern Orthodoxy (around 2%) as sizeable minority religions. According to a 2015 poll
by Gallup International, 12% of Swiss people self-identified as "convinced atheists."
</item 14>

<item 15>
The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints (known as the LDS Church or, informally, the Mormon Church) is a Christian restorationist church that is
considered by its members to be the restoration of the original church founded by Jesus Christ. The church is headquartered in Salt Lake City, Utah, and has
established congregations and built temples worldwide. According to the church, it has over 70,000 missionaries and a membership of nearly 16 million. It is
ranked by the National Council of Churches as the fourth - largest Christian denomination in the United States. It is the largest denomination in the Latter Day
Saint movement founded by Joseph Smith during the period of religious revival known as the Second Great Awakening.
</item 15>

<item 16>
First Great Awakening
The revival began with Jonathan Edwards in Northampton, Massachusetts. Edwards came from Puritan, Calvinist roots, but emphasized the importance and power of
immediate, personal religious experience. Religious experience had to be immediate, he taught. He distrusted hierarchy and catechisms. His sermons were
``solemn, with a distinct and careful enunciation, and a slow cadence. ''His sermons were powerful and attracted a large following. Anglican preacher George
Whitefield visited from England; he continued the movement, traveling throughout the colonies and preaching in a more dramatic and emotional style, accepting
everyone into his audiences. Both Edwards and Whitefield were slave owners and believed that blacks would acquire absolute equality with whites in the
Millennial church.
</item 16>

<item 17>
Mormonism
Mormonism is the predominant religious tradition of the Latter Day Saint movement of Restorationist Christianity. Joseph Smith founded the movement in Western
New York in the 1820s. During the 1830s and 1840s, it distinguished itself from traditional Protestantism. Mormonism represents the faith taught by Smith in the
1840s. After he was killed in 1844, most Mormons followed Brigham Young on his westward journey to the area that became the Utah Territory, calling themselves
The Church of Jesus Christ of Latter - day Saints (LDS Church). Other sects include Mormon fundamentalism, which seeks to maintain practices and doctrines such
as polygamy, and various other small independent denominations. The second - largest Latter Day Saint denomination, the Reorganized Church of Jesus Christ of
Latter - day Saints, since 2001 called the Community of Christ, does not describe itself as ``Mormon '', but instead follows a Trinitarian Christian
restorationist theology, and also considers itself Restorationist in terms of Latter Day Saint doctrine.
</item 17>

<item 18>
New Zealand
The 2013 New Zealand census enumerated a resident population of 4,242,048, an increase of 5.3% over the 2006 figure. As of June 2019, the total population has
risen to an estimated 4,968,960. In 2018 the median age of the New Zealand population was 38.1 years.New Zealand is a predominantly urban country, with 73.0% of
the population living in the seventeen main urban areas (i.e. population 30,000 or greater) and 55.1% living in the four largest cities of Auckland,
Christchurch, Wellington, and Hamilton. New Zealand cities generally rank highly on international livability measures. For instance, in 2016 Auckland was ranked
the world's third most liveable city and Wellington the twelfth by the Mercer Quality of Living Survey.Life expectancy for New Zealanders in 2012 was 84 years
for females, and 80.2 years for males. Life expectancy at birth is forecast to increase from 80 years to 85 years in 2050 and infant mortality is expected to
decline.
</item 18>

<item 19>
Federalism
Some Christians argue that the earliest source of political federalism (or federalism in human institutions; in contrast to theological federalism) is the
ecclesiastical federalism found in the Bible. They point to the structure of the early Christian Church as described (and prescribed, as believed by many) in
the New Testament. In their arguments, this is particularly demonstrated in the Council of Jerusalem, described in Acts chapter 15, where the Apostles and
elders gathered together to govern the Church; the Apostles being representatives of the universal Church, and elders being such for the local church. To this
day, elements of federalism can be found in almost every Christian denomination, some more than others.
</item 19>

<item 20>
Demographics of New Zealand
In June 2016, New Zealand has an estimated population of 4,693,000, up from the 4,027,947 recorded in the 2006 census. The median child birthing age was 30 and
the total fertility rate is 2.1 births per woman in 2010. In Māori populations the median age is 26 and fertility rate 2.8. In 2010 the age - standardised
mortality rate was 3.8 deaths per 1000 (down from 4.8 in 2000) and the infant mortality rate for the total population was 5.1 deaths per 1000 live births. The
life expectancy of a New Zealand child born in 2014 - 16 was 83.4 years for females, and 79.9 years for males. Life expectancy at birth is forecast to increase
from 80 years to 85 years in 2050 and infant mortality is expected to decline.
</item 20>

<item 21>
Protestantism
There are also Christian movements which cross denominational lines and even branches, and cannot be classified on the same level previously mentioned forms.
Evangelicalism is a prominent example. Some of those movements are active exclusively within Protestantism, some are Christian-wide. Transdenominational
movements are sometimes capable of affecting parts of the Roman Catholic Church, such as does it the Charismatic Movement, which aims to incorporate beliefs and
practices similar to Pentecostals into the various branches of Christianity. Neo-charismatic churches are sometimes regarded as a subgroup of the Charismatic
Movement. Nondenominational churches often adopt, or are akin to one of these movements.
</item 21>

<item 22>
Baptists
During the Protestant Reformation, the Church of England (Anglicans) separated from the Roman Catholic Church. There were some Christians who were not content
with the achievements of the mainstream Protestant Reformation. There also were Christians who were disappointed that the Church of England had not made
corrections of what some considered to be errors and abuses. Of those most critical of the Church's direction, some chose to stay and try to make constructive
changes from within the Anglican Church. They became known as "Puritans" and are described by Gourley as cousins of the English Separatists. Others decided they
must leave the Church because of their dissatisfaction and became known as the Separatists.
</item 22>

<item 23>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 23>

<item 24>
History of The Church of Jesus Christ of Latter-day Saints
After Smith's death, a succession crisis ensued, and the majority voted to accept the Quorum of the Twelve, led by Brigham Young, as the church's leading body.
</item 24>

<item 25>
History of New Zealand
On 6 February 1840, Hobson and about forty Māori chiefs signed the Treaty of Waitangi at Waitangi in the Bay of Islands. Copies of the Treaty were subsequently
taken around the country to be signed by other chiefs. A significant number refused to sign or were not asked but, in total, more than five hundred Māori
eventually signed.
</item 25>

<item 26>
Christian Aid
Christian Aid's essential belief is summed up in the statement ``We believe in life before death '', often used alongside the Christian Aid logo. Christian Aid
states it works where the need is greatest, regardless of religion, nationality or race. One of its other messages is`` Poverty Over'', represented by the word
``Over ''highlighted within the word`` Poverty''. It works with 570 local partner organisations in 45 countries around the world to help the world's poorest
communities. It is a major member of the Stop Climate Chaos, The Fairtrade Foundation and Trade Justice Movement campaigns. Christian Aid's headquarters are in
London and it has regional teams across the UK and Ireland. Christian Aid also organises the UK's largest door - to - door collection, Christian Aid Week, which
takes place in May each year.
</item 26>

<item 27>
Protestantism
There are more than 900 million Protestants worldwide,[ad] among approximately 2.4 billion Christians.[ae] In 2010, a total of more than 800 million included
300 million in Sub-Saharan Africa, 260 million in the Americas, 140 million in Asia-Pacific region, 100 million in Europe and 2 million in Middle East-North
Africa. Protestants account for nearly forty percent of Christians worldwide and more than one tenth of the total human population. Various estimates put the
percentage of Protestants in relation to the total number of world's Christians at 33%, 36%, 36.7%, and 40%, while in relation to the world's population at
11.6% and 13%.
</item 27>

<item 28>
New Zealand
Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the
population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main
Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined"
(i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin.
Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%)
and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
</item 28>

<item 29>
Early centers of Christianity
The Apostolic sees claim to have been founded by one or more of the apostles of Jesus, who are said to have dispersed from Jerusalem sometime after the
crucifixion of Jesus, c. 26 -- 36, perhaps following the Great Commission. Early Christians gathered in small private homes, known as house churches, but a
city's whole Christian community would also be called a church -- the Greek noun ἐκκλησία literally means assembly, gathering, or congregation but is translated
as church in most English translations of the New Testament.
</item 29>

<item 30>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 30>

<item 31>
Presbyterianism
The roots of Presbyterianism lie in the European Reformation of the 16th century; the example of John Calvin's Geneva being particularly influential. Most
Reformed churches which trace their history back to Scotland are either presbyterian or congregationalist in government. In the twentieth century, some
Presbyterians played an important role in the ecumenical movement, including the World Council of Churches. Many Presbyterian denominations have found ways of
working together with other Reformed denominations and Christians of other traditions, especially in the World Communion of Reformed Churches. Some Presbyterian
churches have entered into unions with other churches, such as Congregationalists, Lutherans, Anglicans, and Methodists. Presbyterians in the United States came
largely from Scotch-Irish immigrants communities, and also from New England Yankee communities that had originally been Congregational but changed because of an
agreed-upon "Plan of Union of 1801" for frontier areas.
</item 31>

<item 32>
Acts of the Apostles
Luke -- Acts is an attempt to answer a theological problem, namely how the Messiah of the Jews came to have an overwhelmingly non-Jewish church; the answer it
provides, and its central theme, is that the message of Christ was sent to the Gentiles because the Jews rejected it. Luke -- Acts can be also seen as a defense
of (or ``apology ''for) the Jesus movement addressed to the Jews: the bulk of the speeches and sermons in Acts are addressed to Jewish audiences, with the
Romans serving as external arbiters on disputes concerning Jewish customs and law. On the one hand Luke portrays the Christians as a sect of the Jews, and
therefore entitled to legal protection as a recognised religion; on the other, Luke seems unclear as to the future God intends for Jews and Christians,
celebrating the Jewishness of Jesus and his immediate followers while also stressing how the Jews had rejected God's promised Messiah.
</item 32>

<item 33>
Jehovah's Witnesses
Jehovah's Witnesses are perhaps best known for their efforts to spread their beliefs, most notably by visiting people from house to house, distributing
literature published by the Watch Tower Society in 700 languages. The objective is to start a regular "Bible study" with any person who is not already a member,
with the intention that the student be baptized as a member of the group; Witnesses are advised to consider discontinuing Bible studies with students who show
no interest in becoming members. Witnesses are taught they are under a biblical command to engage in public preaching. They are instructed to devote as much
time as possible to their ministry and are required to submit an individual monthly "Field Service Report". Baptized members who fail to report a month of
preaching are termed "irregular" and may be counseled by elders; those who do not submit reports for six consecutive months are termed "inactive".
</item 33>

<item 34>
Eritrea
According to recent estimates, 50% of the population adheres to Christianity, Islam 48%, while 2% of the population follows other religions including
traditional African religion and animism. According to a study made by Pew Research Center, 63% adheres to Christianity and 36% adheres to Islam. Since May
2002, the government of Eritrea has officially recognized the Eritrean Orthodox Tewahedo Church (Oriental Orthodox), Sunni Islam, the Eritrean Catholic Church
(a Metropolitanate sui juris) and the Evangelical Lutheran church. All other faiths and denominations are required to undergo a registration process. Among
other things, the government's registration system requires religious groups to submit personal information on their membership to be allowed to worship.
</item 34>

<item 35>
Catholic Church in Lesotho
Many Christians still practice their traditional cultural beliefs and rituals along with Christianity. The Catholic Church has fused some aspects of local
culture into its services. For example, the singing of hymns during services has developed into a local and traditional way of singing (a repetitive call and
response style) in Sesotho, the indigenous language, as well as English. In addition priests are seen dressed in local dress during services.
</item 35>

<item 36>
Māori migration canoes
According to Te Ara: The Encyclopedia of New Zealand, ``Smith's account went as follows. In 750 AD the Polynesian explorer Kupe discovered an uninhabited New
Zealand. Then in 1000 -- 1100 AD, the Polynesian explorers Toi and Whātonga visited New Zealand, and found it inhabited by a primitive, nomadic people known as
the Moriori. Finally, in 1350 AD a 'great fleet' of seven canoes -- Aotea, Kurahaupō, Mātaatua, Tainui, Tokomaru, Te Arawa and Tākitimu -- all departed from the
Tahitian region at the same time, bringing the people now known as Māori to New Zealand. These were advanced, warlike, agricultural tribes who destroyed the
Moriori. ''
</item 36>

<item 37>
Basotho National Party
The Basotho National Party is a political party in Lesotho, founded in the 1959 as the Basutoland National Party by Leabua Jonathan. He was Prime Minister from
1965 until the coup of 1986.
</item 37>

<item 38>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 38>

<item 39>
Dalit Buddhist movement
The Dalit Buddhist movement (also known as Neo-Buddhist movement) is a socio - political movement by Dalits in India started by B.R. Ambedkar. It radically
re-interpreted Buddhism and created a new school of Buddhism called Navayana. The movement has sought to be a socially and politically engaged form of Buddhism.
</item 39>

<item 40>
Constitutional Movement
The Constitutional Movement was a right wing political group in the United Kingdom. It was formed in 1979 by Andrew Fountaine as the National Front
Constitutional Movement, a splinter group from the National Front. Offering a more moderate alternative to the NF, the Constitutional Movement claimed to have
2000 members by 1980.
</item 40>

<item 41>
Christian
According to 2012 Pew Research Center survey if current trends continue, Christianity will remains the world's largest religion by year 2050. By 2050, the
Christian population is expected to exceed 3 billion. While Muslims have an average of 3.1 children per woman—the highest rate of all religious groups.
Christians are second, with 2.7 children per woman. High birth rates and conversion were cited as the reason for the Christian population growths. A 2015 study
found that approximately 10.2 million Muslim converted to Christianity. Christianity is growing in Africa, Asia, Latin America, Muslim world, and Oceania.
</item 41>

<item 42>
Christian
According to a 2011 Pew Research Center survey, there were 2.2 billion Christians around the world in 2010, up from about 600 million in 1910. By 2050, the
Christian population is expected to exceed 3 billion. According to a 2012 Pew Research Center survey Christianity will remain the world's largest religion in
2050, if current trends continue.
</item 42>

<item 43>
History of The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints traces its origins to western New York, where Joseph Smith, founder of the Latter Day Saint movement, was
raised. Joseph Smith gained a small following in the late 1820s as he was dictating the Book of Mormon, which he said was a translation of words found on a set
of ``golden plates ''that had been buried near his home in western New York by an indigenous American prophet. On April 6, 1830, in western New York, Smith
organized the religion's first legal church entity, the Church of Christ. The church rapidly gained a following, who viewed Smith as their prophet. The main
body of the church moved first to Kirtland, Ohio in the early 1830s, then to Missouri in 1838, where the 1838 Mormon War with other Missouri settlers ensued,
culminating in adherents being expelled from the state under Missouri Executive Order 44 signed by the governor of Missouri. After Missouri, Smith built the
city of Nauvoo, Illinois, near which Smith was killed.
</item 43>

<item 44>
Christian
As of the early 21st century, Christianity has approximately 2.4 billion adherents. The faith represents about a third of the world's population and is the
largest religion in the world. Christians have composed about 33 percent of the world's population for around 100 years. The largest Christian denomination is
the Roman Catholic Church, with 1.17 billion adherents, representing half of all Christians.
</item 44>

<item 45>
Myanmar
According to Pew Research, 7% of the population identifies as Christian; 4% as Muslim; 1% follows traditional animistic beliefs; and 2% follow other religions,
including Mahayana Buddhism, Hinduism, and East Asian religions. However, according to a US State Department's 2010 international religious freedom report,
official statistics are alleged to underestimate the non-Buddhist population. Independent researchers put the Muslim population at 6 to 10% of the
population[citation needed]. Jehovah's Witnesses have been present since 1914 and have about 80 congregations around the country and a branch office in Yangon
publishing in 16 languages. A tiny Jewish community in Rangoon had a synagogue but no resident rabbi to conduct services.
</item 45>

<item 46>
Demographics of New Zealand
Age structure 0 -- 14 years 19.6% 15 -- 64 years 65.5% 65 and over 14.9% Sex ratio Total 0.97 males / female Under 15 1.05 males / female 15 -- 64 years 0.97
males / female 65 and over 0.87 males / female Nationality Nationality New Zealander Major ethnic European 74.0% Minor ethnic Māori 14.9% Asian 11.8% Pacific
peoples 7.4% Language Official English 96.1% Māori 3.7% New Zealand Sign Language 0.5%
</item 46>

<item 47>
Catholic Church in England and Wales
The English Church was brought back under papal authority in 1553 and doctrinal and liturgical conformity at the beginning of the reign of Queen Mary I. The
restoration of papal authority was celebrated by the majority of the nation and enforced by the Marian persecutions against Protestants. Her harshness was a
success but at the cost of alienating a fairly large section of English society which had been moving away from some traditional Catholic devotional practices.
The English it seems were quite caught up with the reforming movement on the Continent. At the time they were neither Calvinist nor Lutheran, but certainly
leaning toward Protestantism (and by the late 16th century, were certainly Protestant).
</item 47>

<item 48>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 48>

<item 49>
Demographics of New Zealand
In 2050 the population is forecast to reach 5.3 million, the median age to rise from 36 years to 43 years and the percentage of people 60 years of age and older
rising from 18 percent to 29 percent. (The number of people aged 65 and over increased by 22 percent between the 2006 and 2013 censuses.) During early migration
in 1858, New Zealand had 131 males for every 100 females, but following changes in migration patterns and the modern longevity advantage of women, females came
to outnumber males in 1971. As of 2012 there are 0.99 males per female, with males dominating under 15 years and females dominating in the 65 years and older
range.
</item 49>

<item 50>
History of New Zealand
The history of New Zealand dates back at least 700 years to when it was discovered and settled by Polynesians, who developed a distinct Māori culture centred on
kinship links and land. The first European explorer to sight New Zealand was Dutch navigator Abel Tasman on 13 December 1642. The Dutch were also the first
non-natives to explore and chart New Zealand's coastline. Captain James Cook, who reached New Zealand in October 1769 on the first of his three voyages, was the
first European explorer to circumnavigate and map New Zealand. From the late 18th century, the country was regularly visited by explorers and other sailors,
missionaries, traders and adventurers. In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs, bringing New Zealand into
the British Empire and giving Māori the same rights as British subjects. There was extensive British settlement throughout the rest of the century and into the
early part of the next century. War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā
(European) ownership, and most Māori subsequently became impoverished.
</item 50>
=== END ITEM id=05ea019e190a867a ===

=== ITEM id=0d2fc899678c6c2e ===
Gold sentences and facts:
Sentence 0: When the Winter War broke out the Finnish Navy moved to occupy the de-militarized Åland Islands and to protect merchant shipping. In the first month of the war, battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto. At Koivisto and Hanko, the batteries forced Soviet battleships to retire with damage. Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed. In December 1939 the ice became so thick that only the ice-breakers could still move. The two coastal defence ships were moved to the harbour in Turku where they were used to strengthen the air-defences of the city. They remained there for the rest of the war.
  Fact 0.0: When the Winter War broke out, the Finnish Navy moved to occupy the de-militarized Åland Islands.
  Fact 0.1: When the Winter War broke out, the Finnish Navy moved to protect merchant shipping.
  Fact 0.2: In the first month of the war, battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto.
  Fact 0.3: At Koivisto and Hanko, the batteries forced Soviet battleships to retire with damage.
  Fact 0.4: Finnish efforts to use submarines ('Vesikko' and 'Saukko') to sink Soviet capital ships failed.
  Fact 0.5: In December 1939 the ice became so thick that only the ice-breakers could still move.
  Fact 0.6: The two coastal defence ships were moved to the harbour in Turku.
  Fact 0.7: At Turku, the two coastal defence ships were used to strengthen the air-defences of the city.
  Fact 0.8: The two coastal defence ships remained in Turku for the rest of the war.
Sentence 1: Väinämöinen was a Finnish coastal defence ship, the sister ship of the Finnish Navy's flagship and also the first ship of her class. She was built at the Crichton-Vulcan shipyard in Turku and was launched in 1932. Following the end of the Continuation War, "Väinämöinen" was handed over to the Soviet Union as war reparations and renamed Vyborg. The ship remained in Soviet hands until her scrapping in 1966.
  Fact 1.0: Väinämöinen was a Finnish coastal defence ship.
  Fact 1.1: Väinämöinen was the sister ship of the Finnish Navy's flagship.
  Fact 1.2: Väinämöinen was the first ship of her class.
  Fact 1.3: Väinämöinen was built at the Crichton-Vulcan shipyard in Turku.
  Fact 1.4: Väinämöinen was launched in 1932.
  Fact 1.5: Following the end of the Continuation War, Väinämöinen was handed over to the Soviet Union as war reparations.
  Fact 1.6: The Soviet Union renamed Väinämöinen Vyborg.
  Fact 1.7: The ship remained in Soviet hands until her scrapping in 1966.

Retrieved items:
<item 1>
Battle of the Bay of Biscay
The Battle of the Bay of Biscay was a naval action that took place on 28 December 1943 during World War II as part of the Atlantic campaign. The battle took
place in the Bay of Biscay between two light cruisers of the British Royal Navy, and a destroyer and a torpedo boat flotilla of the German Kriegsmarine hoping
to intercept and escort a blockade runner. The battle was fought as part of the Allied Operation Stonewall which was to intercept German blockade runners off
the west coast of France. In the confused action that followed the two British cruisers HMS "Enterprise" and HMS "Glasgow" respectively sank "T26", together
with her sister ship "T25" and the destroyer "Z27".
</item 1>

<item 2>
Juhani Kaskeala
Admiral Pauli Juhani Kaskeala (born 26 July 1946, Kuopio) is a senior Finnish admiral and was Chief of Defence of the Finnish Defence Forces from 2001 to August
1, 2009.
</item 2>

<item 3>
HMS Laforey (G99)
HMS "Laforey" was a L-class destroyer of the Royal Navy. She was commissioned in and served during the Second World War, and was torpedoed and sunk by a U-boat
in 1944. She had been adopted by the civil community of Northampton in November 1941.
</item 3>

<item 4>
Finnish Navy
When the Winter War broke out the Finnish Navy moved to occupy the de-militarized Åland Islands and to protect merchant shipping. In the first month of the war,
battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto. At Koivisto and Hanko, the batteries forced Soviet
battleships to retire with damage. Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed. In December 1939 the ice
became so thick that only the ice-breakers could still move. The two coastal defence ships were moved to the harbour in Turku where they were used to strengthen
the air-defences of the city. They remained there for the rest of the war.
</item 4>

<item 5>
German submarine U-109 (1940)
The German submarine "U-109" was a Type IXB U-boat of Nazi Germany's "Kriegsmarine" that operated during World War II. She conducted nine war-patrols, sinking
12 ships and damaging one. All but one of these successes were during the six patrols she carried out under the command of the U-boat ace, Heinrich Bleichrodt.
</item 5>

<item 6>
HMAS Doomba
HMAS "Doomba was a Royal Australian Navy (RAN) warship of World War II. Built for the Royal Navy around the end of World War I as the Hunt-class minesweeper HMS
"Wexford, the ship only saw two years of service before she was decommissioned in 1921 and sold to the Doomba Shipping Company. The vessel was renamed SS
"Doomba", converted into a passenger ship, and operated in the waters around Brisbane until 1939, when she was requisitioned by the RAN for wartime service.
Serving first as an auxiliary minehunter, then an auxiliary anti-submarine vessel, HMAS "Doomba" was purchased outright by the RAN in 1940, and served until
early 1946, when she was sold and converted into a linseed oil lighter. "Doomba" was scuttled off Dee Why, New South Wales in 1976.
</item 6>

<item 7>
Finnish coastal defence ship Ilmarinen
Ilmarinen was a Finnish Navy "Panssarilaiva" ("Armored ship"; a coastal defence ship by British classification). The unit was constructed at the Crichton-Vulcan
shipyard in Turku, Finland, and named after the mythological hero Ilmarinen from the Finnish national epic, the Kalevala. "Ilmarinen" was the flagship of the
Navy from 1 May 1933 until her demise on 13 September 1941.
</item 7>

<item 8>
R-class patrol boat
The R-class patrol boats was a class of Finnish patrol boats, originally constructed as coastal minesweepers. They were modified into patrol boats by the end of
the 1960s and transferred to the Patrol Flotilla and later to the 7th Missile Flotilla. They were then used for sea patrol and as anti-submarine warfare
vessels. They were stricken from the Finnish Navy list in the 1990s. The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger and the
vessels are therefore sometimes referred to as the Rihtniemi and "Ruissalo" classes. However, the Finnish Navy used the designation R class for all five
vessels.
</item 8>

<item 9>
HMAS Vendetta (D08)
HMAS "Vendetta" was one of three "Daring" class destroyers built for and operated by the Royal Australian Navy (RAN). The destroyer was built by Williamstown
Naval Dockyard and entered service in 1958. During her early career, "Vendetta" was deployed to the Far East Strategic Reserve on multiple occasions. In 1965
and 1966, the destroyer undertook deterrence patrols during the Indonesia-Malaysia Confrontation. Along with several runs escorting the troop transport to
Vietnam, from late 1969 to early 1970 "Vendetta" was assigned to combat operations, and became the only Australian-built warship to serve in a shore bombardment
role during the Vietnam War.
</item 9>

<item 10>
John F. Thorson
The United States Army ship which served in the Pacific Ocean at the end of World War II was named in his honor.
</item 10>

<item 11>
Taisto-class motor torpedo boat
In 1943, the Finnish Navy was in great need for new motor torpedo boats and the Finnish ship designer Jarl Linblom studied the Finnish Navy's Italian-designed
motor torpedo boats and improved the design. The improved hull design gave them better seaworthiness and the boats could reach up to without armament. Six were
manufactured at "Turun Veneveistämö" during the war, and called the "Taisto class".
</item 11>

<item 12>
HMS Leeds Castle (P258)
HMS "Leeds Castle" (P258) was a Castle-class patrol ship built by Hall, Russell & Company of Aberdeen, Scotland for the Royal Navy. She was launched in October
1980 and commissioned the following August. She was involved in the 1982 Falklands War, operating between the British territories of Ascension Island, South
Georgia, and the Falkland Islands as a dispatch vessel commanded by Lieutenant-Commander Colin Hamilton.
</item 12>

<item 13>
Battle of the Atlantic
Of the U-boats, 519 were sunk by British, Canadian, or other allied forces, while 175 were destroyed by American forces; 15 were destroyed by Soviets and 73
were scuttled by their crews before the end of the war for various causes.
</item 13>

<item 14>
Finnish coastal defence ship Väinämöinen
Väinämöinen was a Finnish coastal defence ship, the sister ship of the Finnish Navy's flagship and also the first ship of her class. She was built at the
Crichton-Vulcan shipyard in Turku and was launched in 1932. Following the end of the Continuation War, "Väinämöinen" was handed over to the Soviet Union as war
reparations and renamed Vyborg. The ship remained in Soviet hands until her scrapping in 1966.
</item 14>

<item 15>
Battle of the Dalmatian Channels
The Battle of the Dalmatian Channels was a three-day confrontation between three tactical groups of Yugoslav Navy ships and coastal artillery, and a detachment
of naval commandos of the Croatian Navy fought on 14–16 November 1991 during the Croatian War of Independence. On 14 November, the commandos torpedoed the
"Mirna"-class patrol boat PČ-176 "Mukos" close to the island of Brač in the Split Channel of the Adriatic Sea, prompting a Yugoslav naval bombardment of Brač
and Šolta Island the same day. The drifting "Mukos" was salvaged by Croatian civilian boats and was beached at Nečujam bay.
</item 15>

<item 16>
Nigerian Navy
Nigerian Navy Active 1956 -- present Country Nigeria Type Navy Part of Ministry of Defence Nigerian Armed Forces Motto (s) ``Onward Together ''Fleet 2
amphibious tank landing ships 3 frigates 2 offshore patrol vessels 2 minesweepers 9 fast patrol boats 4 patrol cutters 4 corvettes 16 inshore patrol crafts
Engagements Nigerian Civil War First Liberian Civil War Sierra Leone Civil War Conflict in the Niger Delta Boko Haram insurgency Northern Mali War Invasion of
the Gambia Website http://www.navy.mil.ng/ Commanders Commander - in - Chief President Muhammadu Buhari Chief of Naval Staff Vice Admiral Ibok - Ete Ekwe Ibas
Insignia Naval Ensign Naval Ensign (1960 - 1998) Aircraft flown Attack Lynx Reconnaissance Aerostar Trainer AgustaWestland AW109
</item 16>

<item 17>
Svea-class coastal defence ship
The "Svea" class was a class of coastal defence ships of the Swedish Navy. The class comprised "Svea", "Göta" and "Thule".
</item 17>

<item 18>
USS Venus (AK-135)
USS "Venus" (AK-135) was a in the service of the United States Navy in World War II. Originally liberty ship SS "William Williams", named after William
Williams, a signer of the Declaration of Independence, it was taken over by the Navy after being damaged in a torpedo attack and renamed after the planet Venus.
It was the only ship of the Navy to bear this name.
</item 18>

<item 19>
USS Dour (AM-223)
USS "Dour" (AM-223) was an built for the United States Navy during World War II. She was awarded three battle stars for service in the Pacific during World War
II. She was decommissioned in March 1947 and placed in reserve. While she remained in reserve, "Dour" was reclassified as MSF-223 in February 1955 but never
reactivated. In October 1962, she was sold to the Mexican Navy and renamed ARM "DM-16". She was stricken from Mexican Navy service in 1986, but her ultimate
fate is not reported in secondary sources.
</item 19>

<item 20>
Suomi KP/-31
The Suomi KP/-31 went into serial production in 1931 by Tikkakoski Oy and most of these weapons were bought by the Finnish Defence Forces. The Finnish Defence
Forces were equipped with about 4000 Suomi KP/-31 submachine guns when the Winter War started. During the course of the war, the design was altered in February
of 1942 with the addition of a muzzle brake, which increased the submachine gun's overall length by 55 mm and weight by half a pound. The revised version was
designated KP/-31 "SJR" ("suujarru", or "muzzle brake"). Aimo Lahti was displeased with this revision, believing that it decreased muzzle velocity and reduced
the weapon's reliability, and even sought in vain to have the unknown muzzle brake's designer court-martialed. Ultimately, roughly half of the KP/-31s in
Finnish service were of the SJR version.
</item 20>
=== END ITEM id=0d2fc899678c6c2e ===

=== ITEM id=37a117d83e6dbec7 ===
Gold sentences and facts:
Sentence 0: The 2017 U.S. News & World Report's ``Best Law School Rankings ''ranked the FIU College of Law at 100 in the United States. This represents an increase of more than 51 spots since 2009.
  Fact 0.0: The 2017 U.S. News & World Report's "Best Law School Rankings" ranked the FIU College of Law at 100 in the United States.
  Fact 0.1: This ranking represents an increase of more than 51 spots since 2009.
Sentence 1: Abraham D. Lavender (born 1940) is a professor of Sociology at Florida International University in Miami, Florida, where his special areas of interest include ethnic relations, Judaica, political sociology, urban sociology, the sociology of sexuality, and social deviance. He is Editor in Chief of the 'Journal of Spanish, Portuguese, and Italian Crypto Jews', and is past president of the Society for Crypto-Judaic Studies. He has previously been a professor of sociology at St. Mary's College in Maryland, and at the University of Miami. He has taught at FIU since 1990.
  Fact 1.0: Abraham D. Lavender was born in 1940.
  Fact 1.1: Abraham D. Lavender is a professor of Sociology at Florida International University in Miami, Florida.
  Fact 1.2: Abraham D. Lavender's special areas of interest include ethnic relations, Judaica, political sociology, urban sociology, the sociology of sexuality, and social deviance.
  Fact 1.3: Abraham D. Lavender is Editor in Chief of the 'Journal of Spanish, Portuguese, and Italian Crypto Jews'.
  Fact 1.4: Abraham D. Lavender is past president of the Society for Crypto-Judaic Studies.
  Fact 1.5: Abraham D. Lavender was previously a professor of sociology at St. Mary's College in Maryland.
  Fact 1.6: Abraham D. Lavender was previously a professor of sociology at the University of Miami.
  Fact 1.7: Abraham D. Lavender has taught at FIU since 1990.

Retrieved items:
<item 1>
Harvard University
Harvard has been highly ranked by many university rankings. In particular, it has consistently topped the Academic Ranking of World Universities (ARWU) since
2003, and the THE World Reputation Rankings since 2011, when the first time such league tables were published. When the QS and Times were published in
partnership as the THE-QS World University Rankings during 2004-2009, Harvard had also been regarded the first in every year. The University's undergraduate
program has been continuously among the top two in the U.S. News & World Report. In 2014, Harvard topped the University Ranking by Academic Performance (URAP).
It was ranked 8th on the 2013-2014 PayScale College Salary Report and 14th on the 2013 PayScale College Education Value Rankings. From a poll done by The
Princeton Review, Harvard is the second most commonly named "dream college", both for students and parents in 2013, and was the first nominated by parents in
2009. In 2011, the Mines ParisTech : Professional Ranking World Universities ranked Harvard 1st university in the world in terms of number of alumni holding CEO
position in Fortune Global 500 companies.
</item 1>

<item 2>
Brigham Young University
In 2009, the university's Marriott School of Management received a No. 5 ranking by BusinessWeek for its undergraduate programs, and its MBA program was ranked
by several sources: No. 22 ranking by BusinessWeek, No. 16 by Forbes, and No. 29 by U.S. News & World Report. Among regional schools the MBA program was ranked
No. 1 by The Wall Street Journal's most recent ranking (2007), and it was ranked No. 92 among business schools worldwide in 2009 by Financial Times. For 2009,
the university's School of Accountancy, which is housed within the Marriott School, received two No. 3 rankings for its undergraduate program—one by Public
Accounting Report and the other by U.S. News & World Report. The same two reporting agencies also ranked the school's MAcc program No. 3 and No. 8 in the
nation, respectively. In 2010, an article in the Wall Street Journal listing institutions whose graduates were the top-rated by recruiters ranked BYU No. 11.
Using 2010 fiscal year data, the Association of University Technology Managers ranked BYU No.
</item 2>

<item 3>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 3>

<item 4>
Washington University in St. Louis
In the 2015 US News & World Report America's Best Graduate Schools, the law school is ranked 18th nationally, out of over 180 law schools. In particular, its
Clinical Education Program is currently ranked 4th in the nation. This year, the median score placed the average student in the 96th percentile of test takers.
The law school offers a full-time day program, beginning in August, for the J.D. degree. The law school is located in a state-of-the-art building,
Anheuser-Busch Hall (opened in 1997). The building combines traditional architecture, a five-story open-stacks library, an integration of indoor and outdoor
spaces, and the latest wireless and other technologies. National Jurist ranked Washington University 4th among the "25 Most Wired Law Schools."
</item 4>

<item 5>
Yale Law & Policy Review
The Yale Law & Policy Review is a biannual student-run law review at the Yale Law School covering the intersection of law and policy. The 2007 "ExpressO" Guide
to Top Law Reviews ranked the journal first among law and society law reviews based on the number of manuscripts received.
</item 5>

<item 6>
Washington University in St. Louis
Washington University School of Law offers joint-degree programs with the Olin Business School, the Graduate School of Arts and Sciences, the School of
Medicine, and the School of Social Work. It also offers an LLM in Intellectual Property and Technology Law, an LLM in Taxation, an LLM in US Law for Foreign
Lawyers, a Master of Juridical Studies (MJS), and a Juris Scientiae Doctoris (JSD). The law school offers 3 semesters of courses in the Spring, Summer, and
Fall, and requires at least 85 hours of coursework for the JD.
</item 6>

<item 7>
Affirmative action in the United States
UCLA professor Richard H. Sander published an article in the November 2004 issue of the Stanford Law Review that questioned the effectiveness of racial
preferences in law schools. He noted that, prior to his article, there had been no comprehensive study on the effects of affirmative action. The article
presents a study that shows that half of all black law students rank near the bottom of their class after the first year of law school and that black law
students are more likely to drop out of law school and to fail the bar exam. The article offers a tentative estimate that the production of new black lawyers in
the United States would grow by eight percent if affirmative action programs at all law schools were ended. Less qualified black students would attend less
prestigious schools where they would be more closely matched in abilities with their classmates and thus perform relatively better. Sander helped to develop a
socioeconomically-based affirmative action plan for the UCLA School of Law after the passage of Proposition 209 in 1996, which prohibited the use of racial
preferences by public universities in California. This change occurred after studies showed that the graduation rate of blacks at UCLA was 41%, compared to 73%
for whites.
</item 7>

<item 8>
Linda Greenhouse
Linda Joyce Greenhouse (born January 9, 1947) is the Knight Distinguished Journalist in Residence and Joseph M. Goldstein Lecturer in Law at Yale Law School.
She is a Pulitzer Prize-winning reporter who covered the United States Supreme Court for nearly three decades for "The New York Times". She is President of the
American Philosophical Society (since 2017), and a member of the Phi Beta Kappa Senate.
</item 8>

<item 9>
Abraham Lavender
Abraham D. Lavender (born 1940) is a professor of Sociology at Florida International University in Miami, Florida, where his special areas of interest include
ethnic relations, Judaica, political sociology, urban sociology, the sociology of sexuality, and social deviance. He is Editor in Chief of the 'Journal of
Spanish, Portuguese, and Italian Crypto Jews', and is past president of the Society for Crypto-Judaic Studies. He has previously been a professor of sociology
at St. Mary's College in Maryland, and at the University of Miami. He has taught at FIU since 1990.
</item 9>

<item 10>
Florida International University College of Law
The 2017 U.S. News & World Report's ``Best Law School Rankings ''ranked the FIU College of Law at 100 in the United States. This represents an increase of more
than 51 spots since 2009.
</item 10>

<item 11>
Eleanor Swift
Upon graduating from Yale Law School, Eleanor Swift clerked for Judge M. Joseph Blumenfeld of the U.S. District Court in Hartford and for Chief Judge David L.
Bazelon of the U.S. Court of Appeals for the D.C. Circuit. She then practiced in Houston with the firm of Vinson & Elkins.
</item 11>

<item 12>
Affirmative action in the United States
To accommodate the ruling in Hopwood v. Texas banning any use of race in school admissions, the State of Texas passed a law guaranteeing entry to any state
university if a student finished in the top 10% of their graduating class. Florida and California have also replaced racial quotas with class rank and other
criteria. Class rank tends to benefit top students at less competitive high schools, to the detriment of students at more competitive high schools. This effect,
however, may be intentional since less-funded, less competitive schools are more likely to be schools where minority enrollment is high. Critics argue that
class rank is more a measure of one's peers than of one's self. The top 10% rule adds racial diversity only because schools are still highly racially segregated
because of residential patterns. The class rank rule has the same consequence as traditional affirmative action: opening schools to students who would otherwise
not be admitted had the given school used a holistic, merit-based approach. From 1996 to 1998, Texas had merit-based admission to its state universities, and
minority enrollment dropped. The state's adoption of the "top 10 percent" rule returned minority enrollment to pre-1996 levels.
</item 12>

<item 13>
Brigham Young University
For 2016, U.S. News & World Report ranked BYU as tied for 66th for national universities in the United States. A 2013 Quarterly Journal of Economics study of
where the nation's top high school students choose to enroll ranked BYU No. 21 in its peer-reviewed study. The Princeton Review has ranked BYU the best value
for college in 2007, and its library is consistently ranked in the nation's top ten — No. 1 in 2004 and No. 4 in 2007. BYU is also ranked No. 19 in the U.S.
News and World Report's "Great Schools, Great Prices" lineup, and No. 12 in lowest student-incurred debt. Due in part to the school's emphasis on undergraduate
research, in rankings for 2008-2009, BYU was ranked No. 10 nationally for the number of students who go on to earn PhDs, No. 1 nationally for students who go on
to dental school, No. 6 nationally for students who go on to law school, and No. 10 nationally for students who go on to medical school.
</item 13>

<item 14>
Ronald S. Sullivan Jr.
Ronald S. Sullivan Jr. (born December 12, 1966 in Gary, Indiana) is a law professor at Harvard Law School. Sullivan graduated Phi Beta Kappa from Morehouse
College in 1989 and received his Juris Doctor from Harvard Law School in 1994. Prior to joining the Harvard Law School faculty, Sullivan served as the Director
of the Public Defender Service for the District of Columbia.
</item 14>

<item 15>
University of Kansas
In the U.S. News & World Report's "America’s Best Colleges" 2016 issue, KU’s School of Engineering was ranked tied for 90th among national universities.
</item 15>

<item 16>
Perry Belmont
He attended Everest Military Academy in Hamden, Connecticut; and graduated from Harvard College in 1872; attended the law school in the University of Berlin;
and graduated from the Columbia Law School in 1876. He was admitted to the bar that same year.
</item 16>

<item 17>
Washington University in St. Louis
In 2013, Washington University received a record 30,117 applications for a freshman class of 1,500 with an acceptance rate of 13.7%. More than 90% of incoming
freshmen whose high schools ranked were ranked in the top 10% of their high school classes. In 2006, the university ranked fourth overall and second among
private universities in the number of enrolled National Merit Scholar freshmen, according to the National Merit Scholar Corporation's annual report. In 2008,
Washington University was ranked #1 for quality of life according to The Princeton Review, among other top rankings. In addition, the Olin Business School's
undergraduate program is among the top 4 in the country. The Olin Business School's undergraduate program is also among the country's most competitive,
admitting only 14% of applicants in 2007 and ranking #1 in SAT scores with an average composite of 1492 M+CR according to BusinessWeek.
</item 17>

<item 18>
University of Kansas
The city management and urban policy program was ranked first in the nation, and the special education program second, by U.S. News & World Report's 2016
rankings. USN&WR also ranked several programs in the top 25 among U.S. universities.
</item 18>

<item 19>
Virginia Environmental Law Journal
The Virginia Environmental Law Journal is a law review edited by students at the University of Virginia School of Law. The journal covers research and
discussion in the areas of environmental and natural resource law, on a broad array of topics from environmental justice to corporate liability. The Journal is
perennially ranked among the top five environmental law journals in the country.
</item 19>

<item 20>
Samuel Estreicher
Samuel Estreicher (born 1948) is Dwight D. Opperman Professor of Law at New York University School of Law, director of its Center for Labor and Employment and
co-director of its Institute of Judicial Administration. He has published scores of articles and several books on labor law, employment law, employment
discrimination law, U.S. foreign relations law, international law, and Supreme Court decisionmaking.
</item 20>
=== END ITEM id=37a117d83e6dbec7 ===
