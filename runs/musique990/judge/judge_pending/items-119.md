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

=== ITEM id=110bdb03d7b2e62f ===
Gold sentences and facts:
Sentence 0: Post-European-contact Chamorro culture is a combination of American, Spanish, Filipino, other Micronesian Islander and Mexican traditions, with few remaining indigenous pre-Hispanic customs. These influences are manifested in the local language, music, dance, sea navigation, cuisine, fishing, games (such as batu, chonka, estuleks, and bayogu), songs and fashion. During Spanish colonial rule (1668–1898) the majority of the population was converted to Roman Catholicism and religious festivities such as Easter and Christmas became widespread. Post-contact Chamorro cuisine is largely based on corn, and includes tortillas, tamales, atole and chilaquiles, which are a clear influence from Spanish trade between Mesoamerica and Asia. The modern Chamorro language is a Malayo-Polynesian language with much Spanish and Filipino influence. Many Chamorros also have Spanish surnames because of their conversion to Roman Catholic Christianity and the adoption of names from the Catálogo alfabético de apellidos, a phenomenon also common to the Philippines.
  Fact 0.0: Post-European-contact Chamorro culture is a combination of American, Spanish, Filipino, other Micronesian Islander, and Mexican traditions.
  Fact 0.1: Very few indigenous pre-Hispanic Chamorro customs remain.
  Fact 0.2: American, Spanish, Filipino, other Micronesian Islander, and Mexican influences are manifested in the local language, music, dance, sea navigation, cuisine, fishing, games, songs, and fashion.
  Fact 0.3: The games include batu, chonka, estuleks, and bayogu.
  Fact 0.4: During Spanish colonial rule (1668-1898) the majority of the population was converted to Roman Catholicism.
  Fact 0.5: Religious festivities such as Easter and Christmas became widespread during Spanish colonial rule.
  Fact 0.6: Post-contact Chamorro cuisine is largely based on corn.
  Fact 0.7: Post-contact Chamorro cuisine includes tortillas, tamales, atole, and chilaquiles.
  Fact 0.8: Chilaquiles are a clear influence from Spanish trade between Mesoamerica and Asia.
  Fact 0.9: The modern Chamorro language is a Malayo-Polynesian language.
  Fact 0.10: The modern Chamorro language has much Spanish and Filipino influence.
  Fact 0.11: Many Chamorros have Spanish surnames because of their conversion to Roman Catholic Christianity.
  Fact 0.12: Many Chamorros have Spanish surnames because of the adoption of names from the Catalogo alfabetico de apellidos.
  Fact 0.13: The adoption of Spanish surnames is a phenomenon also common to the Philippines.
Sentence 1: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 1.0: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 1.1: There were significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 1.2: Luther began by criticising the sale of indulgences.
  Fact 1.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 1.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 1.5: The Protestant Reformation incorporated doctrinal changes such as complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 1.6: The Protestant Reformation incorporated the belief that faith in Jesus, not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 1.7: The core motivation behind these changes was theological.
  Fact 1.8: Other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, and the perceived corruption of the Roman Curia.
  Fact 1.9: Other factors also included the impact of humanism and the new learning of the Renaissance that questioned much traditional thought.
Sentence 2: Many Christians still practice their traditional cultural beliefs and rituals along with Christianity. The Catholic Church has fused some aspects of local culture into its services. For example, the singing of hymns during services has developed into a local and traditional way of singing (a repetitive call and response style) in Sesotho, the indigenous language, as well as English. In addition priests are seen dressed in local dress during services.
  Fact 2.0: Many Christians still practice their traditional cultural beliefs and rituals along with Christianity.
  Fact 2.1: The Catholic Church has fused some aspects of local culture into its services.
  Fact 2.2: Hymns during services have developed into a local and traditional repetitive call-and-response style of singing in Sesotho, the indigenous language, as well as English.
  Fact 2.3: Priests are seen dressed in local dress during services.
Sentence 3: Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman, disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
  Fact 3.0: Peter Agricola was born on June 29, 1525.
  Fact 3.1: Peter Agricola died on July 5 or 7, 1585.
  Fact 3.2: Peter Agricola was a German Renaissance humanist.
  Fact 3.3: Peter Agricola was an educator, classical scholar, and theologian.
  Fact 3.4: Peter Agricola was a diplomat and statesman.
  Fact 3.5: Peter Agricola was a disciple of Martin Luther.
  Fact 3.6: Peter Agricola was a friend and collaborator of Philipp Melanchthon.

Retrieved items:
<item 1>
Qing dynasty
In the wake of these external defeats, the Guangxu Emperor initiated the Hundred Days' Reform of 1898. Newer, more radical advisers such as Kang Youwei were
given positions of influence. The emperor issued a series of edicts and plans were made to reorganize the bureaucracy, restructure the school system, and
appoint new officials. Opposition from the bureaucracy was immediate and intense. Although she had been involved in the initial reforms, the empress dowager
stepped in to call them off, arrested and executed several reformers, and took over day-to-day control of policy. Yet many of the plans stayed in place, and the
goals of reform were implanted.
</item 1>

<item 2>
Presbyterianism
Presbyterianism is a part of the Reformed tradition within Protestantism which traces its origins to the British Isles. Presbyterian churches derive their name
from the presbyterian form of church government, which is governed by representative assemblies of elders. Many Reformed churches are organized this way, but
the word "Presbyterian," when capitalized, is often applied uniquely to the churches that trace their roots to the Scottish and English churches that bore that
name and English political groups that formed during the English Civil War. Presbyterian theology typically emphasizes the sovereignty of God, the authority of
the Scriptures, and the necessity of grace through faith in Christ. Presbyterian church government was ensured in Scotland by the Acts of Union in 1707 which
created the kingdom of Great Britain. In fact, most Presbyterians found in England can trace a Scottish connection, and the Presbyterian denomination was also
taken to North America mostly by Scots and Scots-Irish immigrants. The Presbyterian denominations in Scotland hold to the theology of John Calvin and his
immediate successors, although there are a range of theological views within contemporary Presbyterianism.
</item 2>

<item 3>
History of The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints traces its origins to western New York, where Joseph Smith, founder of the Latter Day Saint movement, was
raised. Joseph Smith gained a small following in the late 1820s as he was dictating the Book of Mormon, which he said was a translation of words found on a set
of ``golden plates ''that had been buried near his home in western New York by an indigenous American prophet. On April 6, 1830, in western New York, Smith
organized the religion's first legal church entity, the Church of Christ. The church rapidly gained a following, who viewed Smith as their prophet. The main
body of the church moved first to Kirtland, Ohio in the early 1830s, then to Missouri in 1838, where the 1838 Mormon War with other Missouri settlers ensued,
culminating in adherents being expelled from the state under Missouri Executive Order 44 signed by the governor of Missouri. After Missouri, Smith built the
city of Nauvoo, Illinois, near which Smith was killed.
</item 3>

<item 4>
Heresy
Constantine the Great, who along with Licinius had decreed toleration of Christianity in the Roman Empire by what is commonly called the "Edict of Milan", and
was the first Roman Emperor baptized, set precedents for later policy. By Roman law the Emperor was Pontifex Maximus, the high priest of the College of Pontiffs
(Collegium Pontificum) of all recognized religions in ancient Rome. To put an end to the doctrinal debate initiated by Arius, Constantine called the first of
what would afterwards be called the ecumenical councils and then enforced orthodoxy by Imperial authority.
</item 4>

<item 5>
Rebellion of the Alpujarras (1499–1501)
The Rebellion of the Alpujarras (1499–1501) was a series of uprisings by the Muslim population of the Kingdom of Granada, Crown of Castile (formerly, the
Emirate of Granada) against their Catholic rulers. They began in 1499 in the city of Granada in response to mass forced conversion of the Muslim population to
the Catholic faith, which were perceived as violations of the 1491 Treaty of Granada. The uprising in the city quickly died down, but it was followed by more
serious revolts in the nearby mountainous area of the Alpujarras. The Catholic forces, on some occasions led personally by King Ferdinand, succeeded in
suppressing the revolts and inflicted severe punishment on the Muslim population.
</item 5>

<item 6>
Bhoodan movement
The Bhoodan Movement or $6 - Land Gift Movement, was a voluntary land reform movement in India, started by Acharya Vinoba Bhave in 1951 at Pochampally village
in Telangana which is now known as Bhoodan Pochampally.
</item 6>

<item 7>
Spiritual Exercises of Ignatius of Loyola
The Spiritual Exercises of Ignatius of Loyola (Latin original: "Exercitia spiritualia"), composed 1522–1524, are a set of Christian meditations, contemplations,
and prayers written by Saint Ignatius of Loyola, a 16th-century Spanish priest, theologian, and founder of the Society of Jesus (Jesuits). Divided into four
thematic "weeks" of variable length, they are designed to be carried out over a period of 28 to 30 days. They were composed with the intention of helping
participants in religious retreats to discern the will of God in their lives, leading to a personal commitment to follow Jesus whatever the cost. Their
underlying theology has been found agreeable to other Christian denominations who make use of them and also for addressing problems facing society in the 21st
century.
</item 7>

<item 8>
Civil rights movement
The civil rights movement (also known as the African - American civil rights movement, American civil rights movement and other terms) was a decades - long
movement with the goal of securing legal rights for African Americans that other Americans already held. With roots starting in the Reconstruction era during
the late 19th century, the movement resulted in the largest legislative impacts after the direct actions and grassroots protests organized from the mid-1950s
until 1968. Encompassing strategies, various groups, and organized social movements to accomplish the goals of ending legalized racial segregation and
discrimination in the United States, the movement, using major nonviolent campaigns, eventually secured new recognition in federal law and federal protection of
all Americans.
</item 8>

<item 9>
Political philosophy
Political and economic relations were drastically influenced by these theories as the concept of the guild was subordinated to the theory of free trade, and
Roman Catholic dominance of theology was increasingly challenged by Protestant churches subordinate to each nation-state, which also (in a fashion the Roman
Catholic Church often decried angrily) preached in the vulgar or native language of each region. However, the enlightenment was an outright attack on religion,
particularly Christianity. The most outspoken critic of the church in France was François Marie Arouet de Voltaire, a representative figure of the
enlightenment. After Voltaire, religion would never be the same again in France.
</item 9>

<item 10>
Abraham Shimonaya
Mar Abraham Shimonaya (or "Shem'onaya", circa 1862–1915) was a Bishop of the Assyrian Church of the East who converted to Catholicism in 1903 and joined the
Chaldean Catholic Church. Between 1903 and his death in 1915 he was bishop of the Chaldean diocese of Hakkari.
</item 10>

<item 11>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 11>

<item 12>
Middle Ages
Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did
development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen
and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as
Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy,
imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for
scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning.
New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of
the Roman Empire into a more flexible form to fit the needs of the church and government.
</item 12>

<item 13>
Presbyterianism
The roots of Presbyterianism lie in the European Reformation of the 16th century; the example of John Calvin's Geneva being particularly influential. Most
Reformed churches which trace their history back to Scotland are either presbyterian or congregationalist in government. In the twentieth century, some
Presbyterians played an important role in the ecumenical movement, including the World Council of Churches. Many Presbyterian denominations have found ways of
working together with other Reformed denominations and Christians of other traditions, especially in the World Communion of Reformed Churches. Some Presbyterian
churches have entered into unions with other churches, such as Congregationalists, Lutherans, Anglicans, and Methodists. Presbyterians in the United States came
largely from Scotch-Irish immigrants communities, and also from New England Yankee communities that had originally been Congregational but changed because of an
agreed-upon "Plan of Union of 1801" for frontier areas.
</item 13>

<item 14>
Poor People's Campaign
The SCLC announced the campaign on December 4, 1967. King delivered a speech which identified ``a kind of social insanity which could lead to national ruin.
''In January 1968, the SCLC created and distributed an`` Economic Fact Sheet'' with statistics explaining why the campaign was necessary. King avoided providing
specific details about the campaign and attempted to redirect media attention to the values at stake. The Poor People's Campaign held firm to the movement's
commitment to non-violence. ``We are custodians of the philosophy of non-violence, ''said King at a press conference.`` And it has worked''. King originally
wanted the Poor People's Campaign to start in Quitman County, Mississippi because of the intense and visible economic disparity there.
</item 14>

<item 15>
United Church of Canada
The United Church of Canada (French: Église unie du Canada) is a mainline Reformed denomination and the largest Protestant Christian denomination in Canada, and
the largest Canadian Christian denomination after the Catholic Church. In 2011, Statistics Canada reported approximately 2 million people identifying as
adherents. The United Church was founded in 1925 as a merger of four Protestant denominations with a total combined membership of about 600,000 members: the
Methodist Church, Canada, the Congregational Union of Ontario and Quebec, two - thirds of the congregations of the Presbyterian Church in Canada, and the
Association of Local Union Churches, a movement predominantly of the Canadian Prairie provinces. The Canadian Conference of the Evangelical United Brethren
Church joined the United Church of Canada on January 1, 1968.
</item 15>

<item 16>
Protestantism
The use of the phrases as summaries of teaching emerged over time during the Reformation, based on the overarching principle of sola scriptura (by scripture
alone). This idea contains the four main doctrines on the Bible: that its teaching is needed for salvation (necessity); that all the doctrine necessary for
salvation comes from the Bible alone (sufficiency); that everything taught in the Bible is correct (inerrancy); and that, by the Holy Spirit overcoming sin,
believers may read and understand truth from the Bible itself, though understanding is difficult, so the means used to guide individual believers to the true
teaching is often mutual discussion within the church (clarity).
</item 16>

<item 17>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 17>

<item 18>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 18>

<item 19>
Pacem in terris
Pacem in terris () was a papal encyclical issued by Pope John XXIII on 11 April 1963 on the rights and obligations of individuals and of the state, as well as
the proper relations between states. It emphasized human dignity and equality among all people, and made mention of issues such as the rights of women, nuclear
non-proliferation, and the United Nations, all of which it endorsed. It was the last encyclical drafted by John XXIII, who had been diagnosed with cancer in
September 1962 and died two months after the encyclical's completion. Biographer Peter Hebblethwaite called it Pope John's "last will and testament". Published
on Holy Thursday, the Pope called it his "Easter gift".
</item 19>

<item 20>
Huguenots
Louis XIV gained the throne in 1643 and acted increasingly aggressively to force the Huguenots to convert. At first he sent missionaries, backed by a fund to
financially reward converts to Catholicism. Then he imposed penalties, closed Huguenot schools and excluded them from favored professions. Escalating, he
instituted dragonnades, which included the occupation and looting of Huguenot homes by military troops, in an effort to forcibly convert them. In 1685, he
issued the Edict of Fontainebleau, revoking the Edict of Nantes and declaring Protestantism illegal.[citation needed]
</item 20>

<item 21>
Protestantism
There are more than 900 million Protestants worldwide,[ad] among approximately 2.4 billion Christians.[ae] In 2010, a total of more than 800 million included
300 million in Sub-Saharan Africa, 260 million in the Americas, 140 million in Asia-Pacific region, 100 million in Europe and 2 million in Middle East-North
Africa. Protestants account for nearly forty percent of Christians worldwide and more than one tenth of the total human population. Various estimates put the
percentage of Protestants in relation to the total number of world's Christians at 33%, 36%, 36.7%, and 40%, while in relation to the world's population at
11.6% and 13%.
</item 21>

<item 22>
Religion in the United States
The Catholic Church, 68,202,492 members The Southern Baptist Convention, 16,136,044 members The United Methodist Church, 7,679,850 members The Church of Jesus
Christ of Latter - day Saints, 6,157,238 members The Church of God in Christ, 5,499,875 members
</item 22>

<item 23>
Protestantism
As the Reformers wanted all members of the church to be able to read the Bible, education on all levels got a strong boost. By the middle of the eighteenth
century, the literacy rate in England was about 60 per cent, in Scotland 65 per cent, and in Sweden eight of ten men and women were able to read and to write.
Colleges and universities were founded. For example, the Puritans who established Massachusetts Bay Colony in 1628 founded Harvard College only eight years
later. About a dozen other colleges followed in the 18th century, including Yale (1701). Pennsylvania also became a centre of learning.
</item 23>

<item 24>
Dutch Republic
In the Union of Utrecht of 20 January 1579, Holland and Zeeland were granted the right to accept only one religion (in practice, Calvinism). Every other
province had the freedom to regulate the religious question as it wished, although the Union stated every person should be free in the choice of personal
religion and that no person should be prosecuted based on religious choice. William of Orange had been a strong supporter of public and personal freedom of
religion and hoped to unite Protestants and Catholics in the new union, and, for him, the Union was a defeat. In practice, Catholic services in all provinces
were quickly forbidden, and the Reformed Church became the "public" or "privileged" church in the Republic.
</item 24>

<item 25>
Late Middle Ages
In the late 13th and early 14th centuries, a process took place – primarily in Italy but partly also in the Empire – that historians have termed a 'commercial
revolution'. Among the innovations of the period were new forms of partnership and the issuing of insurance, both of which contributed to reducing the risk of
commercial ventures; the bill of exchange and other forms of credit that circumvented the canonical laws for gentiles against usury, and eliminated the dangers
of carrying bullion; and new forms of accounting, in particular double-entry bookkeeping, which allowed for better oversight and accuracy.
</item 25>

<item 26>
Age of Enlightenment
Francesco Algarotti, writing for a growing female audience, published Il Newtonianism per le dame, which was a tremendously popular work and was translated from
Italian into English by Elizabeth Carter. A similar introduction to Newtonianism for women was produced by Henry Pembarton. His A View of Sir Isaac Newton's
Philosophy was published by subscription. Extant records of subscribers show that women from a wide range of social standings purchased the book, indicating the
growing number of scientifically inclined female readers among the middling class. During the Enlightenment, women also began producing popular scientific works
themselves. Sarah Trimmer wrote a successful natural history textbook for children titled The Easy Introduction to the Knowledge of Nature (1782), which was
published for many years after in eleven editions.
</item 26>

<item 27>
Mormonism
Mormonism is the predominant religious tradition of the Latter Day Saint movement of Restorationist Christianity. Joseph Smith founded the movement in Western
New York in the 1820s. During the 1830s and 1840s, it distinguished itself from traditional Protestantism. Mormonism represents the faith taught by Smith in the
1840s. After he was killed in 1844, most Mormons followed Brigham Young on his westward journey to the area that became the Utah Territory, calling themselves
The Church of Jesus Christ of Latter - day Saints (LDS Church). Other sects include Mormon fundamentalism, which seeks to maintain practices and doctrines such
as polygamy, and various other small independent denominations. The second - largest Latter Day Saint denomination, the Reorganized Church of Jesus Christ of
Latter - day Saints, since 2001 called the Community of Christ, does not describe itself as ``Mormon '', but instead follows a Trinitarian Christian
restorationist theology, and also considers itself Restorationist in terms of Latter Day Saint doctrine.
</item 27>

<item 28>
Marian reforms
The Marian reforms of 107 BC were a group of military reforms initiated by Gaius Marius, a statesman and general of the Roman Republic.
</item 28>

<item 29>
Political party
The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this
grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new
coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform
in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade
Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing
urban middle-class, under the long leadership of William Ewart Gladstone.
</item 29>

<item 30>
Protestantism
During the Reformation, the term was hardly used outside of the German politics. The word evangelical (German: evangelisch), which refers to the gospel, was
much more widely used for those involved in the religious movement. Nowadays, this word is still preferred among some of the historical Protestant
denominations, above all the ones in the German-speaking area such as the EKD. The German word evangelisch means Protestant, and is different from the German
evangelikal, which refers to churches shaped by Evangelicalism. The English word evangelical usually refers to Evangelical Protestant churches, and therefore
not to Protestantism as a whole. It traces its roots back to the Puritans in England, where Evangelicalism originated, and then was brought to the United
States. The word reformatorisch is used as an alternative for evangelisch in German, and is different from English reformed (German: reformiert), which refers
to churches shaped by ideas of John Calvin, Huldrych Zwingli and other Reformed theologians.
</item 30>

<item 31>
Presbyterianism
John Knox (1505–1572), a Scot who had spent time studying under Calvin in Geneva, returned to Scotland and urged his countrymen to reform the Church in line
with Calvinist doctrines. After a period of religious convulsion and political conflict culminating in a victory for the Protestant party at the Siege of Leith
the authority of the Church of Rome was abolished in favour of Reformation by the legislation of the Scottish Reformation Parliament in 1560. The Church was
eventually organised by Andrew Melville along Presbyterian lines to become the national Church of Scotland. King James VI and I moved the Church of Scotland
towards an episcopal form of government, and in 1637, James' successor, Charles I and William Laud, the Archbishop of Canterbury, attempted to force the Church
of Scotland to use the Book of Common Prayer. What resulted was an armed insurrection, with many Scots signing the Solemn League and Covenant. The Covenanters
would serve as the government of Scotland for nearly a decade, and would also send military support to the Parliamentarians during the English Civil War.
</item 31>

<item 32>
The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints (known as the LDS Church or, informally, the Mormon Church) is a Christian restorationist church that is
considered by its members to be the restoration of the original church founded by Jesus Christ. The church is headquartered in Salt Lake City, Utah, and has
established congregations and built temples worldwide. According to the church, it has over 70,000 missionaries and a membership of nearly 16 million. It is
ranked by the National Council of Churches as the fourth - largest Christian denomination in the United States. It is the largest denomination in the Latter Day
Saint movement founded by Joseph Smith during the period of religious revival known as the Second Great Awakening.
</item 32>

<item 33>
First Great Awakening
The revival began with Jonathan Edwards in Northampton, Massachusetts. Edwards came from Puritan, Calvinist roots, but emphasized the importance and power of
immediate, personal religious experience. Religious experience had to be immediate, he taught. He distrusted hierarchy and catechisms. His sermons were
``solemn, with a distinct and careful enunciation, and a slow cadence. ''His sermons were powerful and attracted a large following. Anglican preacher George
Whitefield visited from England; he continued the movement, traveling throughout the colonies and preaching in a more dramatic and emotional style, accepting
everyone into his audiences. Both Edwards and Whitefield were slave owners and believed that blacks would acquire absolute equality with whites in the
Millennial church.
</item 33>

<item 34>
History of the Puritans in North America
The Great Migration of Puritans to New England was primarily an exodus of families. Between 1630 and 1640, over 13,000 men, women, and children sailed to
Massachusetts. The religious and political factors behind the Great Migration influenced the demographics of the emigrants. Groups of young men seeking economic
success predominated the Virginia colonies, whereas Puritan ships were laden with ``ordinary ''people, old and young, families as well as individuals. Just a
quarter of the emigrants were in their twenties when they boarded ship in the 1630s, making young adults a minority in New England settlements. The New World
Puritan population was more of a cross section in age of English population than those of other colonies. This meant that the Massachusetts Bay Colony retained
a relatively normal population composition. In the colony of Virginia, the ratio of colonist men to women was 4: 1 in early decades and at least 2: 1 in later
decades, and only limited intermarriage took place with Indian women.
</item 34>

<item 35>
Protestantism
A noteworthy development in 20th-century Protestant Christianity was the rise of the modern Pentecostal movement. Sprung from Methodist and Wesleyan roots, it
arose out of meetings at an urban mission on Azusa Street in Los Angeles. From there it spread around the world, carried by those who experienced what they
believed to be miraculous moves of God there. These Pentecost-like manifestations have steadily been in evidence throughout the history, such as seen in the two
Great Awakenings. Pentecostalism, which in turn birthed the Charismatic movement within already established denominations, continues to be an important force in
Western Christianity.
</item 35>

<item 36>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 36>

<item 37>
Eritrea
In an attempt at reform, Eritrean government officials and NGO representatives have participated in numerous public meetings and dialogues. In these sessions
they have answered questions as fundamental as, "What are human rights?", "Who determines what are human rights?", and "What should take precedence, human or
communal rights?" In 2007, the Eritrean government also banned female genital mutilation. In Regional Assemblies and religious circles, Eritreans themselves
speak out continuously against the use of female circumcision. They cite health concerns and individual freedom as being of primary concern when they say this.
Furthermore, they implore rural peoples to cast away this ancient cultural practice. Additionally, a new movement called Citizens for Democratic Rights in
Eritrea aimed at bringing about dialogue between the government and opposition was formed in early 2009. The group consists of ordinary citizens and some people
close to the government.
</item 37>

<item 38>
Presbyterianism
The biggest Presbyterian church is the National Presbyterian Church in Mexico (Iglesia Nacional Presbiteriana de México), which has around 2,500,000 members and
associates and 3000 congregations, but there are other small denominations like the Associate Reformed Presbyterian Church in Mexico which was founded in 1875
by the Associate Reformed Church in North America. The Independent Presbyterian Church and the Presbyterian Reformed Church in Mexico, the National Conservative
Presbyterian Church in Mexico are existing churches in the Reformed tradition.
</item 38>

<item 39>
Middle Ages
The ecclesiastical structure of the Roman Empire survived the movements and invasions in the west mostly intact, but the papacy was little regarded, and few of
the western bishops looked to the bishop of Rome for religious or political leadership. Many of the popes prior to 750 were more concerned with Byzantine
affairs and eastern theological controversies. The register, or archived copies of the letters, of Pope Gregory the Great (pope 590–604) survived, and of those
more than 850 letters, the vast majority were concerned with affairs in Italy or Constantinople. The only part of Western Europe where the papacy had influence
was Britain, where Gregory had sent the Gregorian mission in 597 to convert the Anglo-Saxons to Christianity. Irish missionaries were most active in Western
Europe between the 5th and the 7th centuries, going first to England and Scotland and then on to the continent. Under such monks as Columba (d. 597) and
Columbanus (d. 615), they founded monasteries, taught in Latin and Greek, and authored secular and religious works.
</item 39>

<item 40>
Religion in ancient Rome
In 295, a certain Maximilian refused military service; in 298 Marcellus renounced his military oath. Both were executed for treason; both were Christians. At
some time around 302, a report of ominous haruspicy in Diocletian's domus and a subsequent (but undated) dictat of placatory sacrifice by the entire military
triggered a series of edicts against Christianity. The first (303 AD) "ordered the destruction of church buildings and Christian texts, forbade services to be
held, degraded ofﬁcials who were Christians, re-enslaved imperial freedmen who were Christians, and reduced the legal rights of all Christians... [Physical] or
capital punishments were not imposed on them" but soon after, several Christians suspected of attempted arson in the palace were executed. The second edict
threatened Christian priests with imprisonment and the third offered them freedom if they performed sacrifice. An edict of 304 enjoined universal sacrifice to
traditional gods, in terms that recall the Decian edict.
</item 40>

<item 41>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 41>

<item 42>
Age of Enlightenment
Though much of Enlightenment political thought was dominated by social contract theorists, both David Hume and Adam Ferguson criticized this camp. Hume's essay
Of the Original Contract argues that governments derived from consent are rarely seen, and civil government is grounded in a ruler's habitual authority and
force. It is precisely because of the ruler's authority over-and-against the subject, that the subject tacitly consents; Hume says that the subjects would
"never imagine that their consent made him sovereign", rather the authority did so. Similarly, Ferguson did not believe citizens built the state, rather
polities grew out of social development. In his 1767 An Essay on the History of Civil Society, Ferguson uses the four stages of progress, a theory that was very
popular in Scotland at the time, to explain how humans advance from a hunting and gathering society to a commercial and civil society without "signing" a social
contract.
</item 42>

<item 43>
Humanism
After 1517, when the new invention of printing made these texts widely available, the Dutch humanist Erasmus, who had studied Greek at the Venetian printing
house of Aldus Manutius, began a philological analysis of the Gospels in the spirit of Valla, comparing the Greek originals with their Latin translations with a
view to correcting errors and discrepancies in the latter. Erasmus, along with the French humanist Jacques Lefèvre d'Étaples, began issuing new translations,
laying the groundwork for the Protestant Reformation. Henceforth Renaissance humanism, particularly in the German North, became concerned with religion, while
Italian and French humanism concentrated increasingly on scholarship and philology addressed to a narrow audience of specialists, studiously avoiding topics
that might offend despotic rulers or which might be seen as corrosive of faith. After the Reformation, critical examination of the Bible did not resume until
the advent of the so-called Higher criticism of the 19th-century German Tübingen school.
</item 43>

<item 44>
Federalism
Some Christians argue that the earliest source of political federalism (or federalism in human institutions; in contrast to theological federalism) is the
ecclesiastical federalism found in the Bible. They point to the structure of the early Christian Church as described (and prescribed, as believed by many) in
the New Testament. In their arguments, this is particularly demonstrated in the Council of Jerusalem, described in Acts chapter 15, where the Apostles and
elders gathered together to govern the Church; the Apostles being representatives of the universal Church, and elders being such for the local church. To this
day, elements of federalism can be found in almost every Christian denomination, some more than others.
</item 44>

<item 45>
Switzerland
Christianity is the predominant religion of Switzerland (about 71% of resident population and 75% of Swiss citizens), divided between the Catholic Church
(38.21% of the population), the Swiss Reformed Church (26.93%), further Protestant churches (2.89%) and other Christian denominations (2.79%). There has been a
recent rise in Evangelicalism. Immigration has brought Islam (4.95%) and Eastern Orthodoxy (around 2%) as sizeable minority religions. According to a 2015 poll
by Gallup International, 12% of Swiss people self-identified as "convinced atheists."
</item 45>

<item 46>
Huguenots
Some Huguenots fought in the Low Countries alongside the Dutch against Spain during the first years of the Dutch Revolt (1568–1609). The Dutch Republic rapidly
became a destination for Huguenot exiles. Early ties were already visible in the "Apologie" of William the Silent, condemning the Spanish Inquisition, which was
written by his court minister, the Huguenot Pierre L'Oyseleur, lord of Villiers. Louise de Coligny, daughter of the murdered Huguenot leader Gaspard de Coligny,
married William the Silent, leader of the Dutch (Calvinist) revolt against Spanish (Catholic) rule. As both spoke French in daily life, their court church in
the Prinsenhof in Delft held services in French. The practice has continued to the present day. The Prinsenhof is one of the 14 active Walloon churches of the
Dutch Reformed Church.
</item 46>

<item 47>
Pope Paul VI
He saw himself as a humble servant for a suffering humanity and demanded significant changes of the rich in North America and Europe in favour of the poor in
the Third World. His positions on birth control, promulgated most famously in the 1968 encyclical Humanae vitae, and other political issues, were often
controversial, especially in Western Europe and North America.
</item 47>

<item 48>
Reginald Pole
Reginald Pole (12 March 1500 -- 17 November 1558) was an English cardinal of the Roman Catholic Church and the last Roman Catholic Archbishop of Canterbury,
holding the office from 1556 to 1558, during the Counter Reformation.
</item 48>

<item 49>
Reformed Political Party
The Reformed Political Party (, SGP) is an orthodox Calvinist political party in the Netherlands. The term "Reformed" is not a reference to political reform but
is a synonym for Calvinism—a major branch of Protestantism. The SGP is the oldest political party in the Netherlands in its current form, and has for its entire
existence been in opposition. The party has, owing to its orthodox political ideals and its traditional role in the opposition, been called a testimonial party.
Since the general election of 2017, it has held 3 of the 150 seats of the House of Representatives.
</item 49>

<item 50>
Acts of the Apostles
Luke -- Acts is an attempt to answer a theological problem, namely how the Messiah of the Jews came to have an overwhelmingly non-Jewish church; the answer it
provides, and its central theme, is that the message of Christ was sent to the Gentiles because the Jews rejected it. Luke -- Acts can be also seen as a defense
of (or ``apology ''for) the Jesus movement addressed to the Jews: the bulk of the speeches and sermons in Acts are addressed to Jewish audiences, with the
Romans serving as external arbiters on disputes concerning Jewish customs and law. On the one hand Luke portrays the Christians as a sect of the Jews, and
therefore entitled to legal protection as a recognised religion; on the other, Luke seems unclear as to the future God intends for Jews and Christians,
celebrating the Jewishness of Jesus and his immediate followers while also stressing how the Jews had rejected God's promised Messiah.
</item 50>

<item 51>
Presbyterianism
Presbyterian history is part of the history of Christianity, but the beginning of Presbyterianism as a distinct movement occurred during the 16th - century
Protestant Reformation. As the Catholic Church resisted the reformers, several different theological movements splintered from the Church and bore different
denominations. Presbyterianism was especially influenced by the French theologian John Calvin, who is credited with the development of Reformed theology, and
the work of John Knox, a Scotsman and a Roman Catholic Priest, who studied with Calvin in Geneva, Switzerland. He brought back Reformed teachings to Scotland.
The Presbyterian church traces its ancestry back primarily to England and Scotland. In August 1560 the Parliament of Scotland adopted the Scots Confession as
the creed of the Scottish Kingdom. In December 1560, the First Book of Discipline was published, outlining important doctrinal issues but also establishing
regulations for church government, including the creation of ten ecclesiastical districts with appointed superintendents which later became known as
presbyteries.
</item 51>

<item 52>
Hundred Days' Reform
The Hundred Days' Reform was a failed 104 - day national, cultural, political, and educational reform movement from 11 June to 22 September 1898 in late Qing
dynasty China. It was undertaken by the young Guangxu Emperor and his reform - minded supporters. Following the issuing of the reformative edicts, a coup d'état
(``The Coup of 1898 '', Wuxu Coup) was perpetrated by powerful conservative opponents led by Empress Dowager Cixi.
</item 52>

<item 53>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 53>

<item 54>
Szlachta
Prior to the Reformation, the Polish nobility were mostly either Roman Catholic or Orthodox with a small group of Muslims. Many families, however, soon adopted
the Reformed faiths. After the Counter-Reformation, when the Roman Catholic Church regained power in Poland, the nobility became almost exclusively Catholic,
despite the fact that Roman Catholicism was not the majority religion in Commonwealth (the Catholic and Orthodox churches each accounted for some 40% of all
citizens population, with the remaining 20% being Jews or members of Protestant denominations). In the 18th century, many followers of Jacob Frank joined the
ranks of Jewish-descended Polish gentry. Although Jewish religion wasn't usually a pretext to block or deprive of noble status, some laws favoured religious
conversion from Judaism to Christianity (see: Neophyte) by rewarding it with ennoblement.
</item 54>

<item 55>
Petrus Ramus
Petrus Ramus (; Anglicized to Peter Ramus ; 1515 – 26 August 1572) was an influential French humanist, logician, and educational reformer. A Protestant convert,
he was one of the most prominent victims of the St. Bartholomew's Day massacre.
</item 55>

<item 56>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 56>

<item 57>
Amsterdam
In the 16th century, the Dutch rebelled against Philip II of Spain and his successors. The main reasons for the uprising were the imposition of new taxes, the
tenth penny, and the religious persecution of Protestants by the newly introduced Inquisition. The revolt escalated into the Eighty Years' War, which ultimately
led to Dutch independence. Strongly pushed by Dutch Revolt leader William the Silent, the Dutch Republic became known for its relative religious tolerance. Jews
from the Iberian Peninsula, Huguenots from France, prosperous merchants and printers from Flanders, and economic and religious refugees from the
Spanish-controlled parts of the Low Countries found safety in Amsterdam. The influx of Flemish printers and the city's intellectual tolerance made Amsterdam a
centre for the European free press.
</item 57>

<item 58>
Pope Paul VI
Paul VI supported the new-found harmony and cooperation with Protestants on so many levels. When Cardinal Augustin Bea went to see him for permission for a
joint Catholic-Protestant translation of the Bible with Protestant Bible societies, the pope walked towards him and exclaimed, "as far as the cooperation with
Bible societies is concerned, I am totally in favour." He issued a formal approval on Pentecost 1967, the feast on which the Holy Spirit descended on the
Christians, overcoming all linguistic difficulties, according to Christian tradition.
</item 58>

<item 59>
History of India
During this period, Bengal witnessed an intellectual awakening that is in some way similar to the Renaissance in Europe during the 16th century, although
Europeans of that age were not confronted with the challenge and influence of alien colonialism. This movement questioned existing orthodoxies, particularly
with respect to women, marriage, the dowry system, the caste system, and religion. One of the earliest social movements that emerged during this time was the
Young Bengal movement, which espoused rationalism and atheism as the common denominators of civil conduct among upper caste educated Hindus. It played an
important role in reawakening Indian minds and intellect across the sub-continent.
</item 59>

<item 60>
Constitutional Movement
The Constitutional Movement was a right wing political group in the United Kingdom. It was formed in 1979 by Andrew Fountaine as the National Front
Constitutional Movement, a splinter group from the National Front. Offering a more moderate alternative to the NF, the Constitutional Movement claimed to have
2000 members by 1980.
</item 60>

<item 61>
Dominican Order
The spiritual tradition of Dominic's Order is punctuated not only by charity, study and preaching, but also by instances of mystical union. The Dominican
emphasis on learning and on charity distinguishes it from other monastic and mendicant orders. As the order first developed on the European continent, learning
continued to be emphasized by these friars and their sisters in Christ. These religious also struggled for a deeply personal, intimate relationship with God.
When the order reached England, many of these attributes were kept, but the English gave the order additional, specialized characteristics. This topic is
discussed below.
</item 61>

<item 62>
Protestantism
Pentecostalism eventually spawned hundreds of new denominations, including large groups such as the Assemblies of God and the Church of God in Christ, both in
the United States and elsewhere. There are over 279 million Pentecostals worldwide, and the movement is growing in many parts of the world, especially the
global South. Since the 1960s, Pentecostalism has increasingly gained acceptance from other Christian traditions, and Pentecostal beliefs concerning Spirit
baptism and spiritual gifts have been embraced by non-Pentecostal Christians in Protestant and Catholic churches through the Charismatic Movement. Together,
Pentecostal and Charismatic Christianity numbers over 500 million adherents.
</item 62>

<item 63>
Self-Strengthening Movement
The Self-Strengthening Movement (), also known as the Westernization or Western Affairs Movement () or Tongzhi Reforms (), c. 1861 – 1895, was a period of
institutional reforms initiated in China during the late Qing dynasty following the military disasters of the Opium Wars against the British Empire and the vast
internal devastation of the Taiping and other concurrent rebellions.
</item 63>

<item 64>
Age of Enlightenment
The "Radical Enlightenment" promoted the concept of separating church and state, an idea that often credited to English philosopher John Locke (1632–1704).
According to his principle of the social contract, Locke said that the government lacked authority in the realm of individual conscience, as this was something
rational people could not cede to the government for it or others to control. For Locke, this created a natural right in the liberty of conscience, which he
said must therefore remain protected from any government authority.
</item 64>

<item 65>
Presbyterianism
Presbyterian denominations that trace their heritage to the British Isles usually organise their church services inspired by the principles in the Directory of
Public Worship, developed by the Westminster Assembly in the 1640s. This directory documented Reformed worship practices and theology adopted and developed over
the preceding century by British Puritans, initially guided by John Calvin and John Knox. It was enacted as law by the Scottish Parliament, and became one of
the foundational documents of Presbyterian church legislation elsewhere.
</item 65>

<item 66>
The First Blast of the Trumpet Against the Monstruous Regiment of Women
The First Blast of the Trumpet Against the Monstruous Regiment of Women is a polemical work by the Scottish reformer John Knox, published in 1558. It attacks
female monarchs, arguing that rule by females is contrary to the Bible.
</item 66>

<item 67>
History of The Church of Jesus Christ of Latter-day Saints
After Smith's death, a succession crisis ensued, and the majority voted to accept the Quorum of the Twelve, led by Brigham Young, as the church's leading body.
</item 67>

<item 68>
Protestantism
There are also Christian movements which cross denominational lines and even branches, and cannot be classified on the same level previously mentioned forms.
Evangelicalism is a prominent example. Some of those movements are active exclusively within Protestantism, some are Christian-wide. Transdenominational
movements are sometimes capable of affecting parts of the Roman Catholic Church, such as does it the Charismatic Movement, which aims to incorporate beliefs and
practices similar to Pentecostals into the various branches of Christianity. Neo-charismatic churches are sometimes regarded as a subgroup of the Charismatic
Movement. Nondenominational churches often adopt, or are akin to one of these movements.
</item 68>

<item 69>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 69>

<item 70>
Szlachta
About that time the "executionist movement" (Polish: "egzekucja praw"--"execution of the laws") began to take form. Its members would seek to curb the power of
the magnates at the Sejm and to strengthen the power of king and country. In 1562 at the Sejm in Piotrków they would force the magnates to return many leased
crown lands to the king, and the king to create a standing army (wojsko kwarciane). One of the most famous members of this movement was Jan Zamoyski. After his
death in 1605, the movement lost its political force.
</item 70>

<item 71>
Jakob Rem
Jakob Rem (June 1546 - 12 October 1618) was an Austrian member of the Society of Jesus, a Catholic evangelical organization, and an early member of the
Congregation of Marian Fathers. He introduced the phrase "Mater admirablis" into the litany.
</item 71>

<item 72>
Huguenots
The revocation forbade Protestant services, required education of children as Catholics, and prohibited emigration. It proved disastrous to the Huguenots and
costly for France. It precipitated civil bloodshed, ruined commerce, and resulted in the illegal flight from the country of hundreds of thousands of
Protestants, many of whom became intellectuals, doctors and business leaders in Britain as well as Holland, Prussia, and South Africa. Four thousand emigrated
to the North American colonies, where they settled in New York and Virginia, especially. The English welcomed the French refugees, providing money from both
government and private agencies to aid their relocation. Those Huguenots who stayed in France became Catholics and were called "new converts".
</item 72>

<item 73>
Huguenots
Stadtholder William III of Orange, who later became King of England, emerged as the strongest opponent of king Louis XIV after the French attacked the Dutch
Republic in 1672. William formed the League of Augsburg as a coalition to oppose Louis and the French state. Consequently, many Huguenots considered the wealthy
and Calvinist Dutch Republic, which led the opposition to Louis XIV, as the most attractive country for exile after the revocation of the Edict of Nantes. They
also found many French-speaking Calvinist churches there.
</item 73>

<item 74>
Age of Enlightenment
In the mid-18th century, Paris became the center of an explosion of philosophic and scientific activity challenging traditional doctrines and dogmas. The
philosophic movement was led by Voltaire and Jean-Jacques Rousseau, who argued for a society based upon reason rather than faith and Catholic doctrine, for a
new civil order based on natural law, and for science based on experiments and observation. The political philosopher Montesquieu introduced the idea of a
separation of powers in a government, a concept which was enthusiastically adopted by the authors of the United States Constitution. While the Philosophes of
the French Enlightenment were not revolutionaries, and many were members of the nobility, their ideas played an important part in undermining the legitimacy of
the Old Regime and shaping the French Revolution.
</item 74>

<item 75>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 75>

<item 76>
Republican Party (United States)
Founded in the Northern states in 1854 by anti-slavery activists, modernizers, ex Whigs and ex Free Soilers, the Republican Party quickly became the principal
opposition to the dominant Democratic Party and the briefly popular Know Nothing Party. The main cause was opposition to the Kansas -- Nebraska Act, which
repealed the Missouri Compromise by which slavery was kept out of Kansas. The Northern Republicans saw the expansion of slavery as a great evil. The first
public meeting of the general ``anti-Nebraska ''movement where the name`` Republican'' was suggested for a new anti-slavery party was held on March 20, 1854, in
a schoolhouse in Ripon, Wisconsin. The name was partly chosen to pay homage to Thomas Jefferson's Republican Party.
</item 76>

<item 77>
Birth control in the United States
Birth control advocacy organizations around the world also began to collaborate. In 1946, Sanger helped found the International Committee on Planned Parenthood,
which evolved into the International Planned Parenthood Federation and soon became the world's largest non-governmental international family planning
organization. In 1952, John D. Rockefeller III founded the influential Population Council. Fear of global overpopulation became a major issue in the 1960s,
generating concerns about pollution, food shortages, and quality of life, leading to well - funded birth control campaigns around the world. The 1994
International Conference on Population and Development and the 1995 Fourth World Conference on Women addressed birth control and influenced human rights
declarations which asserted women's rights to control their own bodies.
</item 77>

<item 78>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 78>

<item 79>
Catholic Church in England and Wales
The English Church was brought back under papal authority in 1553 and doctrinal and liturgical conformity at the beginning of the reign of Queen Mary I. The
restoration of papal authority was celebrated by the majority of the nation and enforced by the Marian persecutions against Protestants. Her harshness was a
success but at the cost of alienating a fairly large section of English society which had been moving away from some traditional Catholic devotional practices.
The English it seems were quite caught up with the reforming movement on the Continent. At the time they were neither Calvinist nor Lutheran, but certainly
leaning toward Protestantism (and by the late 16th century, were certainly Protestant).
</item 79>

<item 80>
Jehovah's Witnesses
Jehovah's Witnesses believe their religion is a restoration of first-century Christianity. Doctrines of Jehovah's Witnesses are established by the Governing
Body, which assumes responsibility for interpreting and applying scripture. The Governing Body does not issue any single, comprehensive "statement of faith",
but prefers to express its doctrinal position in a variety of ways through publications published by the Watch Tower Society. Their publications teach that
doctrinal changes and refinements result from a process of progressive revelation, in which God gradually reveals his will and purpose, and that such
enlightenment or "new light" results from the application of reason and study, the guidance of the holy spirit, and direction from Jesus Christ and angels. The
Society also teaches that members of the Governing Body are helped by the holy spirit to discern "deep truths", which are then considered by the entire
Governing Body before it makes doctrinal decisions. The religion's leadership, while disclaiming divine inspiration and infallibility, is said to provide
"divine guidance" through its teachings described as "based on God's Word thus ... not from men, but from Jehovah."
</item 80>

<item 81>
Baptists
During the Protestant Reformation, the Church of England (Anglicans) separated from the Roman Catholic Church. There were some Christians who were not content
with the achievements of the mainstream Protestant Reformation. There also were Christians who were disappointed that the Church of England had not made
corrections of what some considered to be errors and abuses. Of those most critical of the Church's direction, some chose to stay and try to make constructive
changes from within the Anglican Church. They became known as "Puritans" and are described by Gourley as cousins of the English Separatists. Others decided they
must leave the Church because of their dissatisfaction and became known as the Separatists.
</item 81>

<item 82>
Glorious Revolution
The Glorious Revolution, also called the Revolution of 1688, was the overthrow of King James II of England (James VII of Scotland) by a union of English
Parliamentarians with the Dutch stadtholder William III, Prince of Orange. William's successful invasion of England with a Dutch fleet and army led to his
ascension to the throne as William III of England jointly with his wife, Mary II, James's daughter, after the Declaration of Right, leading to the Bill of
Rights 1689.
</item 82>

<item 83>
Dutch Republic
During the Republic, any person who wished to hold public office had to conform to the Reformed Church and take an oath to this effect. The extent to which
different religions or denominations were persecuted depended much on the time period and regional or city leaders. In the beginning, this was especially
focused on Roman Catholics, being the religion of the enemy. In 17th-century Leiden, for instance, people opening their homes to services could be fined 200
guilders (a year's wage for a skilled tradesman) and banned from the city. Throughout this, however, personal freedom of religion existed and was one factor –
along with economic reasons – in causing large immigration of religious refugees from other parts of Europe.
</item 83>

<item 84>
Jehovah's Witnesses
Jehovah's Witnesses are perhaps best known for their efforts to spread their beliefs, most notably by visiting people from house to house, distributing
literature published by the Watch Tower Society in 700 languages. The objective is to start a regular "Bible study" with any person who is not already a member,
with the intention that the student be baptized as a member of the group; Witnesses are advised to consider discontinuing Bible studies with students who show
no interest in becoming members. Witnesses are taught they are under a biblical command to engage in public preaching. They are instructed to devote as much
time as possible to their ministry and are required to submit an individual monthly "Field Service Report". Baptized members who fail to report a month of
preaching are termed "irregular" and may be counseled by elders; those who do not submit reports for six consecutive months are termed "inactive".
</item 84>

<item 85>
Dutch Reformed Church
The Dutch Reformed Church (in Dutch: Nederlandse Hervormde Kerk or NHK) was the largest Christian denomination in the Netherlands from the onset of the
Protestant Reformation until 1930. It was the foremost Protestant denomination, and -- since 1892 -- one of the two major Reformed denominations along with the
Reformed Churches in the Netherlands.
</item 85>

<item 86>
Huguenots
A term used originally in derision, Huguenot has unclear origins. Various hypotheses have been promoted. The nickname may have been a combined reference to the
Swiss politician Besançon Hugues (died 1532) and the religiously conflicted nature of Swiss republicanism in his time, using a clever derogatory pun on the name
Hugues by way of the Dutch word Huisgenoten (literally housemates), referring to the connotations of a somewhat related word in German Eidgenosse (Confederates
as in "a citizen of one of the states of the Swiss Confederacy"). Geneva was John Calvin's adopted home and the centre of the Calvinist movement. In Geneva,
Hugues, though Catholic, was a leader of the "Confederate Party", so called because it favoured independence from the Duke of Savoy through an alliance between
the city-state of Geneva and the Swiss Confederation.
</item 86>

<item 87>
Huguenots
The label Huguenot was purportedly first applied in France to those conspirators (all of them aristocratic members of the Reformed Church) involved in the
Amboise plot of 1560: a foiled attempt to wrest power in France from the influential House of Guise. The move would have had the side effect of fostering
relations with the Swiss. Thus, Hugues plus Eidgenosse by way of Huisgenoten supposedly became Huguenot, a nickname associating the Protestant cause with
politics unpopular in France.[citation needed]
</item 87>

<item 88>
Huguenots
Huguenot numbers peaked near an estimated two million by 1562, concentrated mainly in the southern and central parts of France, about one-eighth the number of
French Catholics. As Huguenots gained influence and more openly displayed their faith, Catholic hostility grew, in spite of increasingly liberal political
concessions and edicts of toleration from the French crown. A series of religious conflicts followed, known as the Wars of Religion, fought intermittently from
1562 to 1598. The wars finally ended with the granting of the Edict of Nantes, which granted the Huguenots substantial religious, political and military
autonomy.
</item 88>

<item 89>
Presbyterianism
Following the restoration of the monarchy in 1660, Charles II, despite the initial support that he received from the Covenanters, reinstated an episcopal form
of government on the church.
</item 89>

<item 90>
Dalit Buddhist movement
The Dalit Buddhist movement (also known as Neo-Buddhist movement) is a socio - political movement by Dalits in India started by B.R. Ambedkar. It radically
re-interpreted Buddhism and created a new school of Buddhism called Navayana. The movement has sought to be a socially and politically engaged form of Buddhism.
</item 90>

<item 91>
Humanism
Religious humanism is an integration of humanist ethical philosophy with religious rituals and beliefs that centre on human needs, interests, and abilities.
Though practitioners of religious humanism did not officially organise under the name of "humanism" until the late 19th and early 20th centuries, non-theistic
religions paired with human-centred ethical philosophy have a long history. The Cult of Reason (French: Culte de la Raison) was a religion based on deism
devised during the French Revolution by Jacques Hébert, Pierre Gaspard Chaumette and their supporters. In 1793 during the French Revolution, the cathedral Notre
Dame de Paris was turned into a "Temple to Reason" and for a time Lady Liberty replaced the Virgin Mary on several altars. In the 1850s, Auguste Comte, the
Father of Sociology, founded Positivism, a "religion of humanity". One of the earliest forerunners of contemporary chartered humanist organisations was the
Humanistic Religious Association formed in 1853 in London.
</item 91>

<item 92>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 92>

<item 93>
Princeps pastorum
Princeps pastorum (Latin for 'Prince of the shepherds') is the title of an encyclical letter promulgated by Pope John XXIII on 28 November 1959. It is derived
from a biblical passage: I Peter 5:4. In its English translation the letter opens with the phrase "On the day when "the Prince of the shepherds" entrusted to Us
His lambs and sheep". It refers to Jesus Christ.
</item 93>

<item 94>
Katharina von Bora
Katharina von Bora (; 29 January 1499 – 20 December 1552), after her wedding Katharina Luther, also referred to as "die Lutherin" ("the Lutheress"), was the
wife of Martin Luther, German reformer and a seminal figure of the Protestant Reformation. Beyond what is found in the writings of Luther and some of his
contemporaries, little is known about her. Despite this, Katharina is often considered one of the most important participants in the Reformation because of her
role in helping to define Protestant family life and setting the tone for clergy marriages.
</item 94>

<item 95>
Glorious Revolution
The Revolution permanently ended any chance of Catholicism becoming re-established in England. For British Catholics its effects were disastrous both socially
and politically: Catholics were denied the right to vote and sit in the Westminster Parliament for over a century; they were also denied commissions in the
army, and the monarch was forbidden to be Catholic or to marry a Catholic, this latter prohibition remaining in force until 2015. The Revolution led to limited
tolerance for Nonconformist Protestants, although it would be some time before they had full political rights. It has been argued, mainly by Whig historians,
that James's overthrow began modern English parliamentary democracy: the Bill of Rights 1689 has become one of the most important documents in the political
history of Britain and never since has the monarch held absolute power.
</item 95>

<item 96>
Late Middle Ages
The main representatives of the new style, often referred to as ars nova as opposed to the ars antiqua, were the composers Philippe de Vitry and Guillaume de
Machaut. In Italy, where the Provençal troubadours had also found refuge, the corresponding period goes under the name of trecento, and the leading composers
were Giovanni da Cascia, Jacopo da Bologna and Francesco Landini. Prominent reformer of Orthodox Church music from the first half of 14th century was John
Kukuzelis; he also introduced a system of notation widely used in the Balkans in the following centuries.
</item 96>

<item 97>
Constitutional Convention (United States)
Outside the Convention in Philadelphia, there was a national convening of the Society of the Cincinnati. Washington was said to be embarrassed. The 1776 ``old
republican ''delegates like Elbridge Gerry (MA) found anything military or hereditary anathema. The Presbyterian Synod of Philadelphia and New York convention
was meeting to redefine its Confession, dropping the faith requirement for civil authority to prohibit false worship. Protestant Episcopalian Washington
attended a Roman Catholic Mass and dinner. Revolution veteran Jonas Phillips, of the Mikveh Israel Synagogue, petitioned the Convention to avoid a national oath
including belief in both Old and New Testaments. Merchants of Providence, Rhode Island, petitioned for consideration, though their Assembly had not sent a
delegation.
</item 97>

<item 98>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 98>

<item 99>
Joseph Smith
Joseph Smith Jr. (December 23, 1805 -- June 27, 1844) was an American religious leader and founder of Mormonism and the Latter Day Saint movement. When he was
twenty - four, Smith published the Book of Mormon. By the time of his death fourteen years later, he had attracted tens of thousands of followers and founded a
religious culture that continues to the present.
</item 99>

<item 100>
Humanism
This early group was democratically organised, with male and female members participating in the election of the leadership and promoted knowledge of the
sciences, philosophy, and the arts. The Ethical Culture movement was founded in 1876. The movement's founder, Felix Adler, a former member of the Free Religious
Association, conceived of Ethical Culture as a new religion that would retain the ethical message at the heart of all religions. Ethical Culture was religious
in the sense of playing a defining role in people's lives and addressing issues of ultimate concern.
</item 100>
=== END ITEM id=110bdb03d7b2e62f ===
