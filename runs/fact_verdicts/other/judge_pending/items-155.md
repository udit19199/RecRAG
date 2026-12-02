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

=== ITEM id=726726a42a1ade55 ===
Gold sentences and facts:
Sentence 0: The Second Great Awakening occurred in several episodes and over different denominations ; however , the revivals were very similar . As the most effective form of evangelizing during this period , revival meetings cut across geographical boundaries , and the movement quickly spread throughout Kentucky , Tennessee and southern Ohio . Each denomination had assets that allowed it to thrive on the frontier . The Methodists had an efficient organization that depended on itinerant ministers , known as circuit riders , who sought out people in remote frontier locations . The circuit riders came from among the common people , which helped them establish rapport with the frontier families they hoped to convert .
  Fact 0.0: The Second Great Awakening occurred in several episodes.
  Fact 0.1: The Second Great Awakening occurred over different denominations.
  Fact 0.2: The revivals of the Second Great Awakening were very similar to each other.
  Fact 0.3: Revival meetings were the most effective form of evangelizing during this period.
  Fact 0.4: Revival meetings cut across geographical boundaries.
  Fact 0.5: The revival movement quickly spread throughout Kentucky, Tennessee and southern Ohio.
  Fact 0.6: Each denomination had assets that allowed it to thrive on the frontier.
  Fact 0.7: The Methodists had an efficient organization.
  Fact 0.8: The Methodist organization depended on itinerant ministers known as circuit riders.
  Fact 0.9: Circuit riders sought out people in remote frontier locations.
  Fact 0.10: Circuit riders came from among the common people.
  Fact 0.11: Coming from among the common people helped circuit riders establish rapport with the frontier families they hoped to convert.
Sentence 1: The revivals enrolled millions of new members in existing evangelical denominations and led to the formation of new denominations . Many converts believed that the Awakening heralded a new millennial age . The Second Great Awakening stimulated the establishment of many reform movements designed to remedy the evils of society before the anticipated Second Coming of Jesus Christ .
  Fact 1.0: The revivals enrolled millions of new members in existing evangelical denominations.
  Fact 1.1: The revivals led to the formation of new denominations.
  Fact 1.2: Many converts believed that the Awakening heralded a new millennial age.
  Fact 1.3: The Second Great Awakening stimulated the establishment of many reform movements.
  Fact 1.4: The reform movements were designed to remedy the evils of society before the anticipated Second Coming of Jesus Christ.
Sentence 2: In the newly settled frontier regions , the revival was implemented through camp meetings . These often provided the first encounter for some settlers with organized religion , and they were important as social venues . The camp meeting was a religious service of several days ' length with preachers . Settlers in thinly populated areas gathered at the camp meeting for fellowship as well as worship . The sheer exhilaration of participating in a religious revival with crowds of hundreds and perhaps thousands of people inspired the dancing , shouting , and singing associated with these events . The revivals followed an arc of great emotional power , with an emphasis of the individual 's sins and need to turn to Christ , restored by a sense of personal salvation . Upon their return home , most converts joined or created small local churches , which grew rapidly . The Second Great Awakening marked a religious transition in society in America . Many Americans from the Calvinist sect emphasized man 's inability to save themselves and that their only way to be saved was from grace from God .
  Fact 2.0: In the newly settled frontier regions, the revival was implemented through camp meetings.
  Fact 2.1: Camp meetings often provided the first encounter for some settlers with organized religion.
  Fact 2.2: Camp meetings were important as social venues.
  Fact 2.3: A camp meeting was a religious service of several days' length with preachers.
  Fact 2.4: Settlers in thinly populated areas gathered at the camp meeting for fellowship as well as worship.
  Fact 2.5: Participating in a religious revival with crowds of hundreds and perhaps thousands of people was sheer exhilaration.
  Fact 2.6: That exhilaration inspired the dancing, shouting, and singing associated with camp meeting events.
  Fact 2.7: The revivals followed an arc of great emotional power.
  Fact 2.8: The revivals emphasized the individual's sins and need to turn to Christ.
  Fact 2.9: The revivals were restored by a sense of personal salvation.
  Fact 2.10: Upon their return home, most converts joined or created small local churches.
  Fact 2.11: The small local churches grew rapidly.
  Fact 2.12: The Second Great Awakening marked a religious transition in society in America.
  Fact 2.13: Many Americans from the Calvinist sect emphasized man's inability to save themselves.
  Fact 2.14: Many Americans from the Calvinist sect emphasized that their only way to be saved was by grace from God.

Retrieved items:
<item 1>
Second Great Awakening
It is not clear why women converted in larger numbers than men . Various scholarly theories attribute the discrepancy to a reaction to the perceived sinfulness
of youthful frivolity , an inherent greater sense of religiosity in women , a communal reaction to economic insecurity , or an assertion of the self in the face
of patriarchal rule . Husbands , especially in the South , sometimes disapproved of their wives ' conversion , forcing women to choose between submission to God
or their spouses . Church membership and religious activity gave women peer support and place for meaningful activity outside the home , providing many women
with communal identity and shared experiences . Despite the predominance of women in the movement , they were not formally indoctrinated or given leading
ministerial positions . However , women took other public roles ; for example , relaying testimonials about their conversion experience , or assisting sinners (
both male and female ) through the conversion process . Leaders such as Charles Finney saw women 's public prayer as a crucial aspect in preparing a community
for revival and improving their efficacy in conversion . Women also took crucial roles in the conversion and religious upbringing of children .
</item 1>

<item 2>
Second Great Awakening
Many converts believed that the Awakening heralded a new millennial age . The Second Great Awakening stimulated the establishment of many reform movements
designed to remedy the evils of society before the anticipated Second Coming of Jesus Christ . Historians named the Second Great Awakening in the context of the
First Great Awakening of the 1730s and 1740s and of the Third Great Awakening of the late 1850s to early 1900s . These revivals were part of a much larger
Romantic religious movement that was sweeping across Europe at the time , mainly throughout England , Scotland , and Germany .
</item 2>

<item 3>
Second Great Awakening
See Uncommon Christian Ministries Long , Kimberly Bracken . `` The Communion Sermons of James Mcgready : Sacramental Theology and Scots - Irish Piety on the
Kentucky Frontier '' , Journal of Presbyterian History , 2002 80 ( 1 ) : 3 -- 16 . ISSN 0022 - 3883 . JSTOR 23336302 . Loveland Anne C. Southern Evangelicals
and the Social Order , 1800 -- 1860 , ( 1980 ) McLoughlin William G. Modern Revivalism , 1959 . McLoughlin William G. Revivals , Awakenings , and Reform : An
Essay on Religion and Social Change in America , 1607 -- 1977 , 1978 . Marsden , George M. The Evangelical Mind and the New School Presbyterian Experience : A
Case Study of Thought and Theology in Nineteenth - Century America ( 1970 ) . Meyer , Neil . `` Falling for the Lord : Shame , Revivalism , and the Origins of
the Second Great Awakening . ''
</item 3>

<item 4>
Second Great Awakening
The Restoration Movement began during , and was greatly influenced by , the Second Great Awakening . While the leaders of one of the two primary groups making
up this movement , Thomas Campbell and Alexander Campbell , resisted what they saw as the spiritual manipulation of the camp meetings , the revivals contributed
to the development of the other major branch , led by Barton W. Stone . The Southern phase of the Awakening `` was an important matrix of Barton Stone 's reform
movement '' and shaped the evangelistic techniques used by both Stone and the Campbells . Culture and society ( edit ) Efforts to apply Christian teaching to
the resolution of social problems presaged the Social Gospel of the late 19th century . Converts were taught that to achieve salvation they needed not just to
repent personal sin but also work for the moral perfection of society , which meant eradicating sin in all its forms . Thus , evangelical converts were leading
figures in a variety of 19th century reform movements . Congregationalists set up missionary societies to evangelize the western territory of the northern tier
. Members of these groups acted as apostles for the faith , and also as educators and exponents of northeastern urban culture .
</item 4>

<item 5>
Second Great Awakening
Second Great Awakening - wikipedia Second Great Awakening Jump to : navigation , search An engraving of a Methodist camp meeting in 1819 ( Library of Congress )
. Great Awakening First ( c. 1730 -- 1755 ) Second ( c. 1790 -- 1840 ) Third ( c. 1855 -- 1900 ) Fourth ( c. 1960 -- 1980 ) The Second Great Awakening was a
Protestant religious revival during the early 19th century in the United States . The movement began around 1790 , gained momentum by 1800 and , after 1820 ,
membership rose rapidly among Baptist and Methodist congregations whose preachers led the movement . It was past its peak by the late 1850s . The Second Great
Awakening reflected Romanticism characterized by enthusiasm , emotion , and an appeal to the super-natural . It rejected the skeptical rationalism and deism of
the Enlightenment . The revivals enrolled millions of new members in existing evangelical denominations and led to the formation of new denominations . Many
converts believed that the Awakening heralded a new millennial age .
</item 5>

<item 6>
Second Great Awakening
Postmillennialists believed that Christ will return to earth after the `` millennium '' , which could entail either a literal 1,000 years or a figurative ``
long period '' of peace and happiness . Christians thus had a duty to purify society in preparation for that return . This duty extended beyond American borders
to include Christian Restorationism . George Fredrickson argues that Postmillennial theology `` was an impetus to the promotion of Progressive reforms , as
historians have frequently pointed out . '' During the Second Great Awakening of the 1830s , some diviners expected the millennium to arrive in a few years . By
the 1840s , however , the great day had receded to the distant future , and postmillennialism became a more passive religious dimension of the wider middle -
class pursuit of reform and progress . Burned - over district ( edit ) Main article : Burned - over district In the early nineteenth century , western New York
State was called the `` burned - over district '' because of the highly publicized revivals that crisscrossed the region . Charles Finney , a leading revivalist
active in the area , coined the term .
</item 6>

<item 7>
Council of Jerusalem
Jansenists Xavier Monastery dissolution Wars Teresa Vatican I and II Modernism Reformation Protestantism Erasmus Five solae Eucharist Calvinist -- Arminian
debate Arminianism Dort Wars Lutheranism Martin Luther 95 Theses Diet of Worms Melanchthon Orthodoxy Eucharist Book of Concord Calvinism Zwingli Calvin
Presbyterianism Scotland Knox TULIP Dort Three Forms of Unity Westminster Anglicanism Timeline Henry VIII Cranmer Settlement 39 Articles Common Prayer Puritans
Civil War Anabaptism Radical Reformation Grebel Swiss Brethren Müntzer Martyrs ' Synod Menno Simons Smyth 1640 -- 1789 Revivalism English denominations Baptists
Congregationalism First Great Awakening Methodism Millerism Pietism Neo - and Old Lutherans 1789 -- present Camp meeting Holiness movement Independent Catholic
denominations Second Great Awakening Restoration Movement Jehovah 's Witnesses Mormonism Seventh - day Adventist Adventism Third Great Awakening Azusa Revival
Fundamentalism Ecumenism Evangelicalism Jesus movement Mainline Protestant Pentecostalism Charismatics Liberation theology Christian right Christian left
Genocide by ISIL Timeline Missions Timeline Martyrs Theology Eastern Orthodoxy Oriental Orthodoxy Protestantism Catholicism Retrieved from ``
</item 7>

<item 8>
Second Great Awakening
' Synod Menno Simons Smyth 1640 -- 1789 Revivalism English denominations Baptists Congregationalism First Great Awakening Methodism Millerism Pietism Neo - and
Old Lutherans 1789 -- present Camp meeting Holiness movement Independent Catholic denominations Second Great Awakening Restoration Movement Jehovah 's Witnesses
Mormonism Seventh - day Adventist Adventism Third Great Awakening Azusa Revival Fundamentalism Ecumenism Evangelicalism Jesus movement Mainline Protestant
Pentecostalism Charismatics Liberation theology Christian right Christian left Genocide by ISIL Timeline Missions Timeline Martyrs Theology Eastern Orthodoxy
Oriental Orthodoxy Protestantism Catholicism Retrieved from `` https://en.wikipedia.org/w/index.
</item 8>

<item 9>
Second Great Awakening
the Second reflected Romanticism characterized by enthusiasm , emotion , and an appeal to the super-natural . It rejected the skepticism , deism , and
rationalism left over from the Enlightenment . At about the same time , similar movements flourished in Europe . Pietism was sweeping German countries .
Evangelicalism was waxing strong in England . The Second Great Awakening occurred in several episodes and over different denominations ; however , the revivals
were very similar . As the most effective form of evangelizing during this period , revival meetings cut across geographical boundaries , and the movement
quickly spread throughout Kentucky , Tennessee and southern Ohio . Each denomination had assets that allowed it to thrive on the frontier . The Methodists had
an efficient organization that depended on itinerant ministers , known as circuit riders , who sought out people in remote frontier locations . The circuit
riders came from among the common people , which helped them establish rapport with the frontier families they hoped to convert . Theology ( edit ) Main article
: Postmillennialism Postmillennialism theology dominated American Protestantism in the first half of the 19th century .
</item 9>

<item 10>
Second Great Awakening
The Second Great Awakening served as an `` organizing process '' that created `` a religious and educational infrastructure '' across the western frontier that
encompassed social networks , a religious journalism that provided mass communication , and church - related colleges . Publication and education societies
promoted Christian education ; most notable among them was the American Bible Society , founded in 1816 . Women made up a large part of these voluntary
societies . The Female Missionary Society and the Maternal Association , both active in Utica , NY , were highly organized and financially sophisticated women
's organizations responsible for many of the evangelical converts of the New York frontier . There were also societies that broadened their focus from
traditional religious concerns to larger societal ones . These organizations were primarily sponsored by affluent women . They did not stem entirely from the
Second Great Awakening , but the revivalist doctrine and the expectation that one 's conversion would lead to personal action accelerated the role of women 's
social benevolence work . Social activism influenced abolition groups and supporters of the Temperance movement . They began efforts to reform prisons and care
for the handicapped and mentally ill . They believed in the perfectibility of people and were highly moralistic in their endeavors .
</item 10>

<item 11>
Second Great Awakening
a re-emphasis on Wesleyan teachings on sanctification emerged during the Second Great Awakening , leading to a distinction between Mainline Methodism and
Holiness churches . Restoration movement ( edit ) Main article : Restoration Movement See also : Restorationism The idea of restoring a `` primitive '' form of
Christianity grew in popularity in the U.S. after the American Revolution . This desire to restore a purer form of Christianity without an elaborate hierarchy
contributed to the development of many groups during the Second Great Awakening , including the Mormons , Baptists and Shakers . Several factors made the
restoration sentiment particularly appealing during this time period : To immigrants in the early 19th century , the land in the United States seemed pristine ,
edenic and undefiled -- `` the perfect place to recover pure , uncorrupted and original Christianity '' -- and the tradition - bound European churches seemed
out of place in this new setting . A primitive faith based on the Bible alone promised a way to sidestep the competing claims of the many denominations
available and for congregations to find assurance of being right without the security of an established national church . The Restoration Movement began during
, and was greatly influenced by , the Second Great Awakening .
</item 11>

<item 12>
Second Great Awakening
Presbyterian , and early leader of the Restoration Movement Thomas Campbell Presbyterian , then early leader of the Restoration Movement Peter Cartwright ,
Methodist Lorenzo Dow , Methodist Timothy Dwight IV , Congregationalist Charles Finney , Presbyterian & anti-Calvinist `` Black Harry '' Hosier , Methodist ,
the first African American to preach to a white congregation Ann Lee , Shakers Jarena Lee , Methodist , a female AME circuit rider Robert Matthews , cult
following as Matthias the Prophet William Miller , Millerism , forerunner of Adventism Asahel Nettleton , Reformed Benjamin Randall , Free Will Baptist Joseph
Smith , The Church of Jesus Christ of Latter - day Saints Barton Stone , Presbyterian non-Calvinist , then early leader of the Restoration Movement Nathaniel
William Taylor , heterodox Calvinist Ellen G. White , Seventh - day Adventist Church Political implications ( edit ) Revivals and perfectionist hopes of
improving individuals and society continued to increase from 1840 to 1865 across all major denominations , especially in urban areas . Evangelists often
directly addressed issues such as slavery , greed , and poverty , laying the groundwork for later reform movements . The influence of the Awakening continued in
the form of more secular movements .
</item 12>

<item 13>
Second Great Awakening
Great Schism Fall of Constantinople Armenia Georgia Greece Egypt Syria Ethiopia Bulgaria Ottoman Empire Russia America Middle Ages Pelagianism Gregory I Celtic
Germanic Scandinavian Kievan Rus ' Investiture Anselm Abelard Bernard of Clairvaux Bogomils Cathars Crusades Waldensians Inquisition Scholasticism Dominic
Francis Bonaventure Aquinas Wycliffe Avignon Papal Schism Bohemian Reformation Hus Conciliarism Catholicism Primacy development Papacy Timeline Lateran IV Trent
Counter-Reformation Thomas More Leo X Guadalupe Jesuits Jansenists Xavier Monastery dissolution Wars Teresa Vatican I and II Modernism Reformation Protestantism
Erasmus Five solae Eucharist Calvinist -- Arminian debate Arminianism Dort Wars Lutheranism Martin Luther 95 Theses Diet of Worms Melanchthon Orthodoxy
Eucharist Book of Concord Calvinism Zwingli Calvin Presbyterianism Scotland Knox TULIP Dort Three Forms of Unity Westminster Anglicanism Timeline Henry VIII
Cranmer Settlement 39 Articles Common Prayer Puritans Civil War Anabaptism Radical Reformation Grebel Swiss Brethren Müntzer Martyrs ' Synod Menno Simons Smyth
1640 -- 1789 Revivalism English
</item 13>

<item 14>
Second Great Awakening
Charles G. Finney and the Spirit of American Evangelicalism. ( 1996 ) . Hankins , Barry . The Second Great Awakening and the Transcendentalists . Greenwood ,
2004 . Hatch , Nathan O . The Democratization of American Christianity ( 1989 ) . Heyrman , Christine Leigh . Southern Cross : The Beginnings of the Bible Belt
( 1997 ) . Johnson , Charles A . `` The Frontier Camp Meeting : Contemporary and Historical Appraisals , 1805 -- 1840 '' , The Mississippi Valley Historical
Review ( 1950 ) 37 # 1 pp. 91 -- 110 . JSTOR 1888756 . doi : 10.2307 / 1888756 . Kyle , I. Francis , III . An Uncommon Christian : James Brainerd Taylor ,
Forgotten Evangelist in America 's Second Great Awakening ( 2008 ) . See Uncommon Christian Ministries Long , Kimberly Bracken .
</item 14>

<item 15>
Second Great Awakening
West ( edit ) Main article : Revival of 1800 In the newly settled frontier regions , the revival was implemented through camp meetings . These often provided
the first encounter for some settlers with organized religion , and they were important as social venues . The camp meeting was a religious service of several
days ' length with preachers . Settlers in thinly populated areas gathered at the camp meeting for fellowship as well as worship . The sheer exhilaration of
participating in a religious revival with crowds of hundreds and perhaps thousands of people inspired the dancing , shouting , and singing associated with these
events . The revivals followed an arc of great emotional power , with an emphasis of the individual 's sins and need to turn to Christ , restored by a sense of
personal salvation . Upon their return home , most converts joined or created small local churches , which grew rapidly . The Second Great Awakening marked a
religious transition in society in America . Many Americans from the Calvinist sect emphasized man 's inability to save themselves and that their only way to be
saved was from grace from God . The Revival of 1800 in Logan County , Kentucky , began as a traditional Presbyterian sacramental occasion .
</item 15>

<item 16>
Second Great Awakening
Augustine The Reformation Five Solas Synod of Dort Theology ( show ) Theology of John Calvin Covenant theology Lord 's Supper Regulative principle
Predestination in Calvinism Documents ( show ) Institutes of the Christian Religion Geneva Bible Three Forms of Unity Westminster Standards Canons of Dort
Second Helvetic Confession Heidelberg Catechism Belgic Confession La Rochelle Confession Savoy Declaration 1689 Baptist Confession of Faith First Helvetic
Confession Scots Confession Influences ( show ) Huldrych Zwingli Martin Bucer Peter Martyr Vermigli William Farel Heinrich Bullinger John Calvin John Knox
Theodore Beza Francis Turretin Jonathan Edwards Charles Hodge Churches ( show ) Continental Reformed Presbyterian Congregationalist Reformed Baptist Low church
Anglican Peoples ( show ) Afrikaners Huguenots Pilgrims Puritans Largest groups ( show ) World Communion of Reformed Churches World Reformed Fellowship
International Conference of Reformed Churches North American Presbyterian and Reformed Council Presbyterianism in South Korea List of Reformed denominations
Calvinism portal Background ( edit ) Like the First Great Awakening a half century earlier , the Second reflected Romanticism characterized by enthusiasm ,
emotion ,
</item 16>

<item 17>
Second Great Awakening
Charles Finney , a leading revivalist active in the area , coined the term . Linda K. Pritchard uses statistical data to show that compared to the rest of New
York State , the Ohio River Valley in the lower Midwest , and the country as a whole , the religiosity of the Burned - over District was typical rather than
exceptional . West and Tidewater South ( edit ) On the American Frontier , evangelical denominations sent missionary preachers and exhorters out to the people
in the backcountry , which supported the growth of membership among Methodists and Baptists . Revivalists ' techniques were based on the camp meeting , with its
Scottish Presbyterian roots . Most of the Scots - Irish immigrants before the American Revolutionary War settled in the backcountry of Pennsylvania and down the
spine of the Appalachian Mountains . These denominations were based on an interpretation of man 's spiritual equality before God , which led them to recruit
members and preachers from a wide range of classes and all races . Baptists and Methodist revivals were successful in some parts of the Tidewater in the South ,
where an increasing number of common planters , plain folk , and slaves were converted .
</item 17>

<item 18>
Second Great Awakening
The influence of the Awakening continued in the form of more secular movements . In the midst of shifts in theology and church polity , American Christians
began progressive movements to reform society during this period . Known commonly as antebellum reform , this phenomenon included reforms in against the
consumption of alcohol , for women 's rights and abolition of slavery , and a multitude of other issues faced by society . The religious enthusiasm of the
Second Great Awakening was echoed by the new political enthusiasm of the Second Party System . More active participation in politics by more segments of the
population brought religious and moral issues into the political sphere . The spirit of evangelical humanitarian reforms was carried on in the antebellum Whig
party . Historians stress the understanding common among participants of reform as being a part of God 's plan . As a result , local churches saw their roles in
society in purifying the world through the individuals to whom they could bring salvation , and through changes in the law and the creation of institutions .
Interest in transforming the world was applied to mainstream political action , as temperance activists , antislavery advocates , and proponents of other
variations of reform sought to implement their beliefs into national politics .
</item 18>

<item 19>
Second Great Awakening
Contents ( hide ) 1 Spread of revivals 1.1 Background 1.2 Theology 1.3 Burned - over district 1.4 West and Tidewater South 1.5 West 1.6 Church membership soars
2 Subgroups 2.1 Adventism 2.2 Holiness movement 2.3 Restoration Movement 3 Culture and society 4 Slaves and free Africans 5 Women 6 Prominent figures 7
Political implications 8 See also 9 References 10 Further reading 10.1 Historiography Spread of revivals ( edit ) Part of a series on Baptists Background ( show
) Christianity Protestantism Puritanism Anabaptism Doctrine ( show ) Priesthood of all believers Individual soul liberty Separation of church and state Sola
scriptura Congregationalism Ordinances Offices Confessions Key figures ( show ) John Smyth Thomas Helwys Roger Williams John Clarke John Bunyan Shubal Stearns
Andrew Fuller Charles Spurgeon D.N. Jackson James Robinson Graves William Bullein Johnson William Carey Luther Rice Martin Luther King Jr .
</item 19>

<item 20>
Second Great Awakening
While Protestant religion had previously played an important role on the American political scene , the Second Great Awakening strengthened the role it would
play . See also ( edit ) Baptist portal Methodism portal Calvinism portal Seventh - day Adventist Church portal Latter Day Saints portal LDS Church portal
Advent Christian Church Christian revival Christianity in the 19th century The Church of Jesus Christ of Latter - day Saints Cumberland Presbyterian Church
Ethnocultural politics in the United States Holiness movement Restoration Movement Seventh - day Adventist Church References ( edit ) ^ Jump up to : Timothy L.
Smith , Revivalism and Social Reform : American Protestantism on the Eve of the Civil War ( 1957 ) . Jump up ^ Heyrman , Christine Leigh . `` The First Great
Awakening '' . Divining America , TeacherServe . National Humanities Center . Jump up ^ Henry B. Clark ( 1982 ) . Freedom of Religion in America : Historical
Roots , Philosophical Concepts , Contemporary Problems . Transaction Publishers . p. 16 . ^ Jump up to : Nancy Cott , `` Young Women in the Second Great
Awakening in New England , '' Feminist Studies , ( 1975 ) , 3 # 1 p.
</item 20>
=== END ITEM id=726726a42a1ade55 ===

=== ITEM id=89d7321bd0afdccf ===
Gold sentences and facts:
Sentence 0: The Eagles headed into their bye week with the best record in the NFL ( 8 -- 1 ) , and with Wentz leading the NFL MVP discussion with an NFL - leading 23 touchdowns to 5 interceptions . During their bye , the Eagles signed former Giants offensive tackle Will Beatty and former Saints linebacker Dannell Ellerbe to not only add depth but also players with Super Bowl experiences . Coming off of the bye week , the Philadelphia Eagles entered a Sunday night showdown with the defending NFC East champion Dallas Cowboys . The Eagles came out sluggish and trailed 9 -- 7 at the half . The team exploded in the second half though , rattling off 30 unanswered points to soundly defeat their rival by a final score of 37 -- 9 . The Eagles were rolling on a nine - game winning streak after a huge blowout win over the Chicago Bears . The Eagles traveled to Seattle in Week 13 in a huge Sunday Night showdown against Russell Wilson and the Seattle Seahawks . The Eagles struggled throughout the whole game , blowing many scoring opportunities and allowing Wilson to throw 3 touchdowns . The Eagles lost 24 -- 10 , ending their win streak . However , the Eagles bounced back in Week 14 win over the Los Angeles Rams in a tough 43 -- 35 win . However , Carson Wentz left the game in the third quarter with a knee injury . It was later found out that Wentz tore his ACL , ending his MVP caliber season . Backup Nick Foles would once again take over as starting quarterback . In Foles 's first start against the New York Giants , he would lead them back from a 20 -- 7 deficit and score 4 touchdowns and win the game 34 -- 29 . Foles struggled in the last two games of the season against the Oakland Raiders and the Dallas Cowboys , and threw a touchdown and 2 interceptions in that span . Despite this , the Eagles finished 13 -- 3 and secured the top seed in the NFC . The Eagles opened as the underdogs , the first time in history that a No. 1 seed has opened up the postseason as an underdog . Despite this , Foles would lead the Eagles past the Atlanta Falcons in the Divisional Round 15 -- 10 . In the next game Foles and the Eagles annihilated the Minnesota Vikings 38 -- 7 in the NFC Championship nicknamed the Minneapolis Massacre , mocking the Minneapolis Miracle from their previous playoff victory . Foles had his best game since week 15 and threw for 352 passing yards and 3 touchdowns including an impressive flea flicker touchdown pass . This win marked the franchise 's third Super Bowl appearance and a berth in Super Bowl LII for a 2005 rematch against Tom Brady and the New England Patriots .
  Fact 0.0: The Eagles headed into their bye week with the best record in the NFL, at 8-1.
  Fact 0.1: Carson Wentz was leading the NFL MVP discussion.
  Fact 0.2: Wentz had an NFL-leading 23 touchdowns.
  Fact 0.3: Wentz had 5 interceptions.
  Fact 0.4: During their bye, the Eagles signed former Giants offensive tackle Will Beatty.
  Fact 0.5: During their bye, the Eagles signed former Saints linebacker Dannell Ellerbe.
  Fact 0.6: The signings added depth to the Eagles.
  Fact 0.7: Beatty and Ellerbe have Super Bowl experience.
  Fact 0.8: Coming off the bye week, the Eagles entered a Sunday night showdown with the defending NFC East champion Dallas Cowboys.
  Fact 0.9: The Eagles came out sluggish against the Cowboys and trailed 9-7 at the half.
  Fact 0.10: In the second half, the Eagles scored 30 unanswered points.
  Fact 0.11: The Eagles defeated the Cowboys 37-9.
  Fact 0.12: The Eagles were on a nine-game winning streak.
  Fact 0.13: The nine-game winning streak came after a huge blowout win over the Chicago Bears.
  Fact 0.14: The Eagles traveled to Seattle in Week 13 for a Sunday Night showdown against Russell Wilson and the Seattle Seahawks.
  Fact 0.15: The Eagles struggled throughout that game, blowing many scoring opportunities.
  Fact 0.16: Wilson threw 3 touchdowns in that game.
  Fact 0.17: The Eagles lost to Seattle 24-10.
  Fact 0.18: The loss ended the Eagles' win streak.
  Fact 0.19: The Eagles bounced back in Week 14 with a tough 43-35 win over the Los Angeles Rams.
  Fact 0.20: Carson Wentz left the game in the third quarter with a knee injury.
  Fact 0.21: It was later found that Wentz tore his ACL.
  Fact 0.22: The ACL tear ended Wentz's MVP-caliber season.
  Fact 0.23: Backup Nick Foles would once again take over as starting quarterback.
  Fact 0.24: In Foles's first start against the New York Giants, he led the Eagles back from a 20-7 deficit.
  Fact 0.25: In that game, Foles scored 4 touchdowns.
  Fact 0.26: The Eagles won that game 34-29.
  Fact 0.27: Foles struggled in the last two games of the season against the Oakland Raiders and the Dallas Cowboys.
  Fact 0.28: Across those two games, Foles threw a touchdown and 2 interceptions.
  Fact 0.29: Despite this, the Eagles finished 13-3.
  Fact 0.30: The Eagles secured the top seed in the NFC.
  Fact 0.31: The Eagles opened the postseason as underdogs.
  Fact 0.32: It was the first time in history that a No. 1 seed opened the postseason as an underdog.
  Fact 0.33: Foles led the Eagles past the Atlanta Falcons 15-10 in the Divisional Round.
  Fact 0.34: In the next game, Foles and the Eagles annihilated the Minnesota Vikings 38-7 in the NFC Championship.
  Fact 0.35: That NFC Championship game was nicknamed the Minneapolis Massacre.
  Fact 0.36: The nickname mocked the Minneapolis Miracle from the Eagles' previous playoff victory.
  Fact 0.37: Foles had his best game since week 15 in the NFC Championship.
  Fact 0.38: Foles threw for 352 passing yards in that game.
  Fact 0.39: Foles threw 3 touchdowns in that game, including an impressive flea flicker touchdown pass.
  Fact 0.40: The win marked the franchise's third Super Bowl appearance.
  Fact 0.41: The win gave the Eagles a berth in Super Bowl LII.
  Fact 0.42: Super Bowl LII was a rematch of 2005 against Tom Brady and the New England Patriots.
Sentence 1: Playoff record ( all - time ) : 22 -- 21 ( last appearance after beating New England Patriots in Super Bowl LII )
  Fact 1.0: The Eagles' all-time playoff record is 22-21.
  Fact 1.1: The record is as of their last appearance, after beating the New England Patriots in Super Bowl LII.

Retrieved items:
<item 1>
Philadelphia Eagles
Foles had his best game since week 15 and threw for 352 passing yards and 3 touchdowns including an impressive flea flicker touchdown pass . This win marked the
franchise 's third Super Bowl appearance and a berth in Super Bowl LII for a 2005 rematch against Tom Brady and the New England Patriots . With Foles at the
helm , the Eagles started off the game strong , leading the Patriots 22 -- 12 at halftime . In the second half the Patriots gained momentum and for the first
time took the lead in the 4th quarter 33 -- 32 . The Eagles rallied back and scored an 11 - yard Touchdown to tight end Zach Ertz . Later the Eagles converted
on a 46 - yard field goal by Jake Elliott to lead 41 -- 33 . On the final play of the game with 9 seconds left , Brady threw a hail - mary pass directed toward
tight end Rob Gronkowski which was bobbled by Patrick Robinson before being dropped in the end - zone as time expired , securing the win for the Eagles 41 -- 33
, and ending the 58 - year long championship drought .
</item 1>

<item 2>
Super Bowl XXXIX
The Eagles failed to recover their ensuing onside kick attempt , with Christian Fauria catching the ball cleanly and sliding down to seal possession for New
England . The Patriots then played it safe by running the ball 3 times and forcing Philadelphia to use all of its timeouts . New England punter Josh Miller then
pinned the Eagles back at their own 4 - yard line with just 46 seconds left in the game . Philadelphia then tried one last desperate drive to win or tie the
game . But on first down , McNabb was pressured into making a rushed pass to Westbrook at the line of scrimmage . Instead of dropping the pass to stop the clock
, Westbrook made the mistake of catching the ball and was immediately tackled for no gain , keeping the clock running and forcing the Eagles to run back to the
line of scrimmage for their next play with no huddle . On second down , McNabb threw an incomplete pass intended for Owens . Finally on third down , McNabb
threw a pass that deflected off of the outstretched fingertips of Smith and into the arms of Harrison for an interception with nine seconds left .
</item 2>

<item 3>
Super Bowl XXXIX
The next year , the Patriots , having faltered down the stretch , entered those playoffs as the second seed behind the Broncos , who then defeated New England
in the AFC Title Game that year en route to a title of their own in Super Bowl 50 . Two years later , the Patriots , defending champions themselves from Super
Bowl LI , returned to repeat their title only to lose the aforementioned Super Bowl LII . Final statistics ( edit ) Sources : NFL.com Super Bowl XXXIX , Super
Bowl XXXIX Play Finder NE , Super Bowl XXXIX Play Finder Phi Statistical comparison ( edit ) New England Patriots Philadelphia Eagles First downs 21 24 First
downs rushing 6 First downs passing 14 18 First downs penalty Third down efficiency 4 / 12 9 / 16 Fourth down efficiency 0 / 0 0 / 0 Net yards rushing 112 45
Rushing attempts 28 17 Yards per rush 4.0 2.
</item 3>

<item 4>
Philadelphia Eagles
Season records Main article : List of Philadelphia Eagles seasons Regular season record ( all - time ) : 568 -- 594 -- 26 Playoff record ( all - time ) : 22 --
21 ( last appearance after beating New England Patriots in Super Bowl LII ) Most points in a season : 474 points ( 2014 ) NFL championships won : 4 ( 3 before
the 1967 NFL - AFL merger created the Super Bowl ) Super Bowls won : 1 out of 3 appearances Passing leader ( all - time ) : Donovan McNabb -- 32,873 yards
Rushing leader ( all - time ) : LeSean McCoy -- 6,792 yards Receiving leader ( all - time ) : Harold Carmichael -- 8,978 yards Winningest coach ( all - time ) :
Andy Reid -- 130 wins Top player by approximate value ( all - time ) : Donovan McNabb -- 126 AV Rivalries New York Giants Main article : Eagles -- Giants
rivalry One of the NFL 's oldest , this rivalry began on October 15 , 1933 when the Giants defeated the newly founded Eagles 56 -- 0 .
</item 4>

<item 5>
Philadelphia Eagles
`` Eagles -- Giants among top rivalries '' . Philadelphia Inquirer . p . D6 . Jump up ^ `` Eagles search ends with Vermeil '' . St Petersburg Times . February 9
, 1976 . Retrieved November 5 , 2013 . Jump up ^ `` The World 's Most Valuable Sports Teams No. 11 Philadelphia Eagles '' . Forbes.com . July 12 , 2011 .
Retrieved February 11 , 2013 . Jump up ^ Heath , John . `` Denver 's Brian Dawkins : An Ageless Wolverine '' . BroncoTalk . Retrieved 24 April 2012 . Jump up ^
Dan Gelston ( Oct 26 , 2008 ) . `` Westbrook Helps Eagles Soar Above Falcons , Win 500th Game '' . NBC 10 Philadelphia . Retrieved February 11 , 2013 . Jump up
^ `` Vick , Eagles agree to 2 - year deal '' . ESPN.com . August 14 , 2009 . Retrieved February 11 , 2013 .
</item 5>

<item 6>
Super Bowl XXXIX
The 19 yard gain , and a roughing - the - passer penalty on Philadelphia defensive lineman Corey Simon on the same play , set up kicker Adam Vinatieri 's 22 -
yard field goal with 8 : 43 left in the game to increase the score 24 -- 14 in favor of New England . In all three Patriots ' Super Bowl wins in the decade ,
they held a double digit lead in the 4th quarter . The Eagles responded with a long McNabb completion to Owens . However , after reaching the New England 36 -
yard line , McNabb fired a pass over the head of Dorsey Levens , where Tedy Bruschi was waiting to intercept it at the Patriots 24 - yard line . At this point ,
there was only 7 : 20 to play in the game , with the Patriots still up by 10 points . The Eagles did force New England to punt , and got the ball back at their
own 21 - yard line , but with 5 : 40 left in the game . The Eagles then drove 79 yards in 13 plays , however they used a full huddle for the entire drive .
</item 6>

<item 7>
Super Bowl XXXIX
Super Bowl XXXIX - wikipedia Super Bowl XXXIX Jump to : navigation , search Super Bowl XXXIX New England Patriots ( AFC ) Philadelphia Eagles ( NFC ) 24 21
Total NE 0 7 7 10 24 PHI 0 7 7 7 21 Date February 6 , 2005 ( 2005 - 02 - 06 ) Stadium Alltel Stadium , Jacksonville , Florida MVP Deion Branch , Wide Receiver
Favorite Patriots by 7 Referee Terry McAulay Attendance 78,125 Future Hall of Famers Patriots : None Eagles : Brian Dawkins , Terrell Owens Ceremonies National
anthem The combined choirs of the U.S. Military Academy , the U.S. Naval Academy , the U.S. Air Force Academy , and the U.S. Coast Guard Academy , and U.S. Army
Herald Trumpets .
</item 7>

<item 8>
Philadelphia Eagles
As a result , the Eagles and Steelers no longer played each other every year . Currently they are scheduled to meet once every four years in the regular season
, the most recent meeting being in 2016 at Philadelphia , with the Eagles winning 34 - 3 . The Steelers have lost nine straight games on the road against the
Eagles dating back to 1966 , which was also the start of the Super Bowl era . The Eagles lead the all - time series 47 -- 28 -- 3 . Logo and uniforms See also :
Uniform ( American football ) and footnote about Eagles ' uniform numbers . For several decades , the Eagles ' colors were kelly green , silver , and white . In
1954 , the Eagles , along with the Baltimore Colts , became the second team ever in the NFL to put a logo on their helmets , with silver wings on a kelly green
helmet . In 1969 , the team wore two helmet versions : Kelly green with white wings in road games , and white with kelly green wings at home . From 1970 to ' 73
, they wore the white helmets with Kelly green wings exclusively before switching back to Kelly green helmets with silver wings .
</item 8>

<item 9>
Super Bowl XXXIX
It was the first time New England trailed during the entire postseason . On their ensuing drive , the Patriots moved the ball to the Eagles four - yard line ,
mainly on plays by running back Corey Dillon , who caught two screen passes for 29 yards and rushed for 25 . But quarterback Tom Brady fumbled the ball on a
fake handoff Play - action pass and Philadelphia defender Darwin Walker recovered it . However , the Eagles could not take advantage of the turnover and had to
punt after 3 plays . Eagles punter Dirk Johnson 's punt went just 29 yards , giving the Patriots the ball at Philadelphia 's 37 - yard line . The Patriots then
drove 37 yards to score on Brady 's 4 - yard pass to receiver David Givens with 1 : 10 remaining in the period , tying the game 7 -- 7 by halftime . It was only
the second halftime tie in Super Bowl history and the first time both of the game 's first two quarters ended tied .
</item 9>

<item 10>
Super Bowl XXXIX
For the Eagles , with the loss , the city of Philadelphia would not see its first championship since the 76ers swept the 1983 NBA Finals until the next time
their city 's teams played for a championship , when the Phillies won the 2008 World Series . The Eagles did not return to the Super Bowl until 2017 , also with
a 13 - 3 record , and defeating the Falcons and Vikings in the playoffs . The Eagles and the Patriots met again in Super Bowl LII , following the 2017 season ,
with the Eagles taking their revenge 41 -- 33 . This is the last time that a team has won back - to - back Super Bowls , with the Patriots losing their second
playoff game a year later and then , for the next eight years , every team either losing their first playoff game or missing them altogether . The streak was
broken in 2014 when the Seahawks defeated the Panthers and ultimately advanced to the Super Bowl , only to lose to a Patriots goal line stand .
</item 10>

<item 11>
Super Bowl XXXIX
However , McNabb 's second chance was wasted as he threw an interception to safety Rodney Harrison on the next play . This was Donovan McNabb 's first red zone
interception of the season . The Eagles defense then forced New England to a three - and - out on their ensuing possession , and Philadelphia got great field
position by receiving the punt at the Patriots 45 - yard line . But once again , they gave up another turnover : tight end L.J. Smith lost a fumble while being
tackled by defensive back Randall Gay , and Eugene Wilson recovered the ball at the 38 . Brady takes the snap Brady throws a pass Second quarter ( edit ) The
Eagles defense once again forced New England to punt , and got the ball back at their own 19 - yard line . Aided by a pair of completions from McNabb to wide
receiver Todd Pinkston for gains of 17 and 40 yards , the Eagles drove 81 yards in nine plays and scored on McNabb 's six - yard touchdown pass to Tight End LJ
Smith , taking a 7 -- 0 lead with 9 : 55 left in the second quarter .
</item 11>

<item 12>
Super Bowl XXXIX
Game Summary ( edit ) The Eagles on offense First quarter ( edit ) On the first drive of the game , Eagles quarterback Donovan McNabb fumbled while being sacked
by New England linebacker Willie McGinest , and the Patriots recovered the ball at Philadelphia 's 34 - yard line . Fortunately for the Eagles , coach Andy Reid
's instant replay challenge overruled the fumble ; officials ruled that McNabb had been down by contact before the ball came out of his hands . Later in the
quarter after each team had punted twice , McNabb completed a 30 - yard pass to Terrell Owens , with a roughing the passer penalty adding 9 yards , moving the
ball inside the Patriots 20 - yard line . However , linebacker Mike Vrabel sacked McNabb for a 16 - yard loss on the next play . On the following play , the
Eagles once again appeared to turn the ball over : McNabb 's pass was intercepted in the end zone by Patriots defensive back Asante Samuel , but it was
nullified by an illegal contact penalty on linebacker Roman Phifer , moving the ball back inside the 20 and giving the Eagles a first down .
</item 12>

<item 13>
Philadelphia Eagles
Although McNabb threw 3 touchdown passes and 357 yards in the game , and the score was tied 14 -- 14 going into the fourth quarter , the Patriots outscored the
Eagles and scored ten straight points . McNabb completed a 30 - yard touchdown pass , and the Eagles defense held the Patriots to a 3 and out , but a crucial
interception with 46 seconds left on the clock secured their fate . 2005 - 2012 Brian Dawkins was one of the premier safeties in the NFL , and earned him the
role of Eagles ' defensive captain , and a mainstay on the Eagles . The team took a step back in 2005 with a 6 -- 10 record . McNabb had played with a sports
hernia and a broken thumb , starting 4 -- 2 but losing three in a row , before McNabb finally succumbs to injury and is out for the rest of the season . For
obnoxious behavior and a feud with McNabb , Owens was suspended after 7 games , eventually being cut .
</item 13>

<item 14>
Philadelphia Eagles
Philadelphia Eagles . September 9 , 2016 . Retrieved September 17 , 2017 . Jump up ^ `` Philadelphia Eagles Team Capsule '' ( PDF ) . 2017 Official National
Football League Record and Fact Book . National Football League . August 22 , 2017 . Retrieved September 17 , 2017 . Jump up ^ `` Top 10 NFL Rivalries Of All
Time : No. 4 Giants - Eagles '' . Sports Illustrated . December 15 , 2005 . Retrieved September 17 , 2017 . Jump up ^ Chadiha , Jeffri ( October 31 , 2007 ) .
`` Ranking the NFL 's best rivalries : Where does Colts - Pats fit ? '' . ESPN.com . Retrieved April 12 , 2008 . Jump up ^ Bryan , Dave ( September 20 , 2016 )
. `` After 8 Straight Losses , Steelers Looking For Philadelphia Freedom Sunday Against Eagles '' . SteelersDepot.com . Retrieved September 17 , 2017 .
</item 14>

<item 15>
Philadelphia Eagles
ESPN.com placed Eagles fans fourth in the league in its 2008 survey , citing the connection between the team 's performance and the mood of the city . The last
home game which was blacked out on television in the Philadelphia market as a result of not being sold out was against the Arizona Cardinals on Sunday ,
September 12 , 1999 , which was Andy Reid 's first home game as new head coach of the Eagles . The studies note that -- win or lose -- Eagles fans can be
counted on to pack their stadium . As of August 2008 , the team had sold out 71 consecutive games , and 70,000 were on the team 's waiting list for season
tickets . Despite finishing with a 6 -- 10 record in the 2005 season , the Eagles ranked second in the NFL in merchandise sales , and single - game tickets for
the next season were sold out minutes after phone and Internet lines opened . Eagles fans have also been known to chant the famous , `` E-A-G-L-E-S -- Eagles !
! ''
</item 15>

<item 16>
Super Bowl XXXIX
Third quarter ( edit ) On the opening drive of the second half , Patriots wide receiver Deion Branch caught 4 passes for 71 yards on a drive that ended with
Brady 's 2 - yard touchdown pass to Vrabel , who lined up at the tight end spot on the play . The Eagles later tied the game with 3 : 39 left in the third
period with a 74 - yard , 10 - play drive that was capped by McNabb 's 10 - yard touchdown pass to running back Brian Westbrook . For the first time in Super
Bowl history , the game was tied going into the fourth quarter . Fourth quarter ( edit ) Early in the final period , the Patriots put together a 9 - play , 66 -
yard scoring drive that was keyed by 3 plays from running back Kevin Faulk , who caught 2 passes for 27 combined yards and rushed once for 12 . Dillon capped
off the drive with a 2 - yard touchdown run to give the Patriots a 21 -- 14 lead . Then after forcing another Eagles punt , Branch made a spectacular catch ,
taking the ball out of the hands of cornerback Sheldon Brown .
</item 16>

<item 17>
Super Bowl XXXIX
The Patriots , who entered the Super Bowl after compiling a 14 -- 2 regular season record , became the first team since the 1997 -- 1998 Denver Broncos to win
consecutive Super Bowls . New England also became the second team after the Dallas Cowboys to win three Super Bowls in four years . The Eagles were making their
second Super Bowl appearance after posting a 13 -- 3 regular season record . The game was close throughout , with the teams battling to a 14 -- 14 tie by the
end of the third quarter . The Patriots then scored 10 points in the 4th quarter with Corey Dillon 's 2 - yard touchdown run and Adam Vinatieri 's 22 - yard
field goal . The Eagles then cut their deficit to 24 -- 21 , with quarterback Donovan McNabb 's 30 - yard touchdown pass to receiver Greg Lewis , with 1 : 48
remaining in the game but could not sustain the comeback . Overall , New England forced four turnovers , while Patriots wide receiver Deion Branch was named
Super Bowl MVP for recording 133 receiving yards and tied the Super Bowl record with 11 catches .
</item 17>

<item 18>
Philadelphia Eagles
The team consistently ranks in the top three in attendance and has sold out every game since the 1999 season . In a Sports Illustrated poll of 321 NFL players ,
Eagles fans were selected the most intimidating fans in the NFL . Contents ( hide ) 1 Franchise history 1.1 1931 -- 1960 1.2 1961 -- 1975 1.3 1976 -- 1984 1.4
1985 -- 1993 1.5 Lurie era ( 1994 -- present ) 1.5. 1 Andy Reid era ( 1999 -- 2012 ) 1.5. 1.1 2004 Season and Super Bowl XXXIX 1.5. 1.2 2005 - 2012 1.5. 2 Chip
Kelly era ( 2013 -- 2015 ) 1.5. 2.1 Doug Pederson era ( 2016 -- present ) 1.5. 3 2016 1.5. 3.1 2017 : First Super Bowl championship 2 Season records 3 Rivalries
3.
</item 18>

<item 19>
Super Bowl XXXIX
Tom Brady took a knee to run out the clock , clinching the 3rd Super Bowl title in 4 years for the Patriots , and in the eyes of many establishing themselves as
a dynasty . Adam Vinatieri warms up before the game An Eagles offensive play Philadelphia kicks off after scoring a touchdown Brian Westbrook 's touchdown catch
( photo 1 of 2 ) Brian Westbrook 's touchdown catch ( photo 2 of 2 ) Box score ( edit ) Super Bowl XXXIX : New England Patriots 24 , Philadelphia Eagles 21
Total Patriots ( AFC ) 0 7 7 10 24 Eagles ( NFC ) 0 7 7 7 21 at Alltel Stadium , Jacksonville , Florida Date : February 6 , 2005 Game time : 6 : 38 p.m. EST
Game weather : 59 ° F ( 15 ° C ) , clear ( hide ) Scoring summary Quarter Time Drive Team Scoring information Score Plays Yards TOP NE PHI 9 : 55 9 81 4 : 36
PHI L.J.
</item 19>

<item 20>
Super Bowl XXXIX
Head coach : Bill Belichick Coaches : Romeo Crennel Brian Daboll Jeff Davidson Ivan Fears Pepper Johnson Josh McDaniels Eric Mangini Matt Patricia Markus Paul
Dean Pees Dante Scarnecchia Brad Seely Cory Undlin Charlie Weis Mike Woicik New England Patriots Founded in 1960 Formerly the Boston Patriots ( 1960 -- 70 )
Based and headquartered in Foxborough , Massachusetts Franchise Franchise History Hall of Fame Patriot Place Seasons Players Coaches First - round draft picks
Starting quarterbacks Strategy Broadcasters Stadiums Nickerson Field Fenway Park Alumni Stadium Harvard Stadium Foxboro Stadium Gillette Stadium Culture Billy
Sullivan Robert Kraft Jonathan Kraft Pat Patriot Cheerleaders `` I 'm Shipping Up to Boston '' `` Crazy Train '' `` Your Love '' Patriot Reign Family Guy ``
Patriot Games '' `` 3 Acts of God '' `` Gronkowsbees '' `` Stunning and Brave '' ( South Park episode ) Lore Snowplow Game St. Louis Stallions Tuck Rule Game 16
- 0 Spygate 2007 game vs. New York Giants Helmet Catch Butt fumble Deflategate 28 -- 3 Philly Special Rivalries Buffalo Bills Miami Dolphins New York Jets
Baltimore Ravens Denver Broncos Indianapolis
</item 20>
=== END ITEM id=89d7321bd0afdccf ===

=== ITEM id=6e3b8186bd05e70c ===
Gold sentences and facts:
Sentence 0: 3:10 to Yuma is a 2007 American Western film directed by James Mangold and produced by Cathy Konrad, and starring Russell Crowe and Christian Bale in the lead roles, with supporting performances by Peter Fonda, Gretchen Mol, Ben Foster, Dallas Roberts, Alan Tudyk, Vinessa Shaw, and Logan Lerman.
  Fact 0.0: 3:10 to Yuma is a 2007 American Western film.
  Fact 0.1: 3:10 to Yuma was directed by James Mangold.
  Fact 0.2: 3:10 to Yuma was produced by Cathy Konrad.
  Fact 0.3: Russell Crowe and Christian Bale star in the lead roles of 3:10 to Yuma.
  Fact 0.4: Peter Fonda, Gretchen Mol, Ben Foster, Dallas Roberts, Alan Tudyk, Vinessa Shaw, and Logan Lerman have supporting performances in 3:10 to Yuma.
Sentence 1: Alan Wray Tudyk ( ; born March 16, 1971) is an American actor and voice actor known for his roles as Hoban "Wash" Washburne in the space western television series "Firefly" and movie "Serenity", Alpha in the science fiction TV series "Dollhouse", Tucker McGee in "Tucker & Dale vs. Evil", Steve the Pirate in "", and Wat in "A Knight's Tale".
  Fact 1.0: Alan Wray Tudyk was born on March 16, 1971.
  Fact 1.1: Alan Tudyk is an American actor.
  Fact 1.2: Alan Tudyk is an American voice actor.
  Fact 1.3: Alan Tudyk is known for playing Hoban "Wash" Washburne in the space western television series "Firefly" and in the movie "Serenity".
  Fact 1.4: Alan Tudyk is known for playing Alpha in the science fiction TV series "Dollhouse".
  Fact 1.5: Alan Tudyk is known for playing Tucker McGee in "Tucker & Dale vs. Evil".
  Fact 1.6: Alan Tudyk is known for playing Steve the Pirate in "" (the title is missing from the source sentence).
  Fact 1.7: Alan Tudyk is known for playing Wat in "A Knight's Tale".

Retrieved items:
<item 1>
Dean Jones (actor)
Dean Carroll Jones (January 25, 1931 – September 1, 2015) was an American actor best known for his roles as Agent Zeke Kelso in "That Darn Cat!

" (1965), Jim Douglas in "The Love Bug" (1968), Albert Dooley in "The Million Dollar Duck" (1971; for which he received a Golden Globe nomination) and Dr.
Herman Varnick in "Beethoven" (1992).
</item 1>

<item 2>
James Garner filmography
The following is the filmography for American actor James Garner.

 Garner was known for prominent roles in films such as "Sayonara" (1957) with Marlon Brando, "Cash McCall" (1960) with Natalie Wood, "The Great Escape" (1963)
with Steve McQueen, "The Thrill of It All" (1963) with Doris Day, "Move Over, Darling" (1963) with Doris Day, "The Wheeler Dealers" (1963) with Lee Remick,
Paddy Chayevsky's "The Americanization of Emily" (1964) with Julie Andrews, "Hour of the Gun" (1967), "Marlowe" (1969) with Bruce Lee, "Support Your Local
Sheriff!

"
</item 2>

<item 3>
M'fundo Morrison
Mfundo Morrison (born September 5, 1974 in Rome, Georgia) is an American actor, voice over artist and filmmaker.

 He portrayed Quartermaine family member Justus Ward on the multi Emmy award winning hit show "General Hospital".

 He had a reoccurring role on the multi award winning "Closer" playing FBI Agent Wayne Horlacher.

 He has starred in multiple films and theatre productions to critical acclaim.

 Morrison was voted "General Hospital"s sexiest male star, Ebony magazine hottest bachelor.

 He is also an Emmy nominated voice over artist.

 He started his own production company and has several projects in development, he also creates content for all media.
</item 3>

<item 4>
Rogue One
Rogue One: A Star Wars Story, or simply Rogue One, is a 2016 American epic space opera film directed by Gareth Edwards.

 The screenplay by Chris Weitz and Tony Gilroy is from a story by John Knoll and Gary Whitta.

 It was produced by Lucasfilm and distributed by Walt Disney Studios Motion Pictures.

 It is the first installment of the "Star Wars" "Anthology" series, set immediately before the events of the original "Star Wars" film.

 The cast includes Felicity Jones, Diego Luna, Riz Ahmed, Ben Mendelsohn, Donnie Yen, Mads Mikkelsen, Alan Tudyk, Jiang Wen and Forest Whitaker.

 "Rogue One" follows a group of rebels on a mission to steal the plans for the Death Star, the Galactic Empire's superweapon.
</item 4>

<item 5>
3:10 to Yuma (2007 film)
3:10 to Yuma is a 2007 American Western film directed by James Mangold and produced by Cathy Konrad, and starring Russell Crowe and Christian Bale in the lead
roles, with supporting performances by Peter Fonda, Gretchen Mol, Ben Foster, Dallas Roberts, Alan Tudyk, Vinessa Shaw, and Logan Lerman.

 It is about a drought-impoverished rancher (Bale) who takes on the dangerous job of taking a notorious outlaw (Crowe) to justice.

 It is a remake of the , making it the second adaptation of Elmore Leonard's short story "Three-Ten to Yuma".

 Filming took place in various locations in New Mexico.

 "3:10 to Yuma" opened September 7, 2007, in the United States and received positive reviews from critics.
</item 5>

<item 6>
Mel Gibson filmography
Mel Gibson, AO, is an American actor, director, producer and screenwriter who made his acting debut on the Australian television drama series "The Sullivans"
(1976– 1983).

 While a student at the National Institute of Dramatic Art in Sydney, he was given an uncredited role in "I Never Promised You a Rose Garden" and subsequently
appeared as a leading actor in the micro budget surf drama "Summer City" (both in 1977).

 Gibson rose to prominence during the Australian New Wave cinema movement in the early 1980s, having appeared in his breakthrough role in George Miller's
dystopian action film "Mad Max" (1979), portraying the eponymous hero.

 He reprised the role in its sequels, "Mad Max 2" (1981) and "Mad Max Beyond Thunderdome" (1985).

 He appeared in Peter Weir's war drama "Gallipoli" (1981) and the romantic drama "The Year of Living Dangerously" (1982).
</item 6>

<item 7>
The Appaloosa
The Appaloosa (also known as Southwest to Sonora) is a 1966 American Western film Technicolor (set in the 1870s) from Universal Pictures starring Marlon Brando,
Anjanette Comer and John Saxon, who was nominated for a Golden Globe for Best Supporting Actor for his portrayal of a Mexican bandit.

 The film was directed by Sidney J. Furie, and shot in Wrightwood, Antelope Valley, and Lake Los Angeles, California, St. George, Utah, and Colorado City,
Arizona.
</item 7>

<item 8>
Alan Tudyk
Alan Wray Tudyk ( ; born March 16, 1971) is an American actor and voice actor known for his roles as Hoban "Wash" Washburne in the space western television
series "Firefly" and movie "Serenity", Alpha in the science fiction TV series "Dollhouse", Tucker McGee in "Tucker & Dale vs. Evil", Steve the Pirate in "", and
Wat in "A Knight's Tale".

 He also co-starred on the ABC sitcom "Suburgatory".

 Tudyk had a supporting role in the film "42" as baseball manager Ben Chapman and voiced roles in every Walt Disney Animation Studios film to date starting with
"Wreck-It Ralph".

 He has also featured in the web series "Con Man" and the films "" and "Rogue One: A Star Wars Story".
</item 8>

<item 9>
Henry Murdoch
Henry Murdoch (17 September, 1920 - 24 April, 1987), born as George Henry Murdock, was an Australian aboriginal actor and stockman who appeared in Australian
films of the 1940s and 1950s.

 He was working as stockman in Rockhampton when discovered by Ralph Smart, who was helping make "The Overlanders" (1946).

 The film's director, Harry Watt, later claimed Murdoch and fellow aboriginal actor Clyde Combo "proved to be first-class actors and were exceedingly quick
witted and intelligent.

 They certainly disproved the conventional idea that the Australian aboriginal is an animalistic caveman."
</item 9>

<item 10>
Brian Ralston
Brian Ralston (born April 12, 1974) is a composer and musician living in Los Angeles.

 Ralston is a graduate of the University of Arizona and the USC Thornton School of Music Scoring for Motion Pictures and Television program.

 Brian's latest film is the 2017 drama Rose starring Cybill Shepherd, James Brolin and Pam Grier.

 In 2012 he scored the 20th Century Fox inspirational sports film Crooked Arrows, starring Brandon Routh, directed by Steve Rash.

 He has also composed music for the television series "Angel" (Season 4) and scores to the theatrical motion pictures "9/Tenths", directed by Bob Degus
("Pleasantville") starring Gabrielle Anwar, Henry Ian Cusick and Dave Ortiz, the Magnolia Pictures teen heist movie Graduation directed by Mike Mayer and
starring Adam Arkin, Shannon Lucio, Chris Marquette, Riley Smith and Chris Lowell, and the dramatic feature Don't Fade Away directed by Luke Kasdan, starring
Beau Bridges, Mischa Barton and Ryan Kwanten.
</item 10>

<item 11>
James Garner filmography
(1969) with Walter Brennan, "Murphy's Romance" (1985) with Sally Field, "Sunset" (1988) with Bruce Willis, "Maverick" (1994) with Mel Gibson and Jodie Foster,
"Divine Secrets of the Ya-Ya Sisterhood" (2002), and "The Notebook" (2004) with Ryan Gosling and Rachel McAdams.

 His television series credits include portraying Bret Maverick in "Maverick" (1957–1962) and "Bret Maverick" (1981–1982), Jim Rockford in "The Rockford Files"
(1974–1980), and Jim Egan in "8 Simple Rules" (2003–2005).
</item 11>

<item 12>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 12>

<item 13>
The Man from Snowy River (1982 film)
The Man from Snowy River is a 1982 Australian drama film based on the Banjo Paterson poem "The Man from Snowy River".

 The film had a cast including Kirk Douglas in a dual role as the brothers Harrison (a character who appeared frequently in Paterson's poems) and Spur, Jack
Thompson as Clancy, Tom Burlinson as Jim Craig, Sigrid Thornton as Harrison's daughter Jessica, Terence Donovan as Jim's father Henry Craig, and Chris Haywood
as Curly.
</item 13>

<item 14>
Deadfall (2012 film)
Deadfall is a 2012 American crime drama film directed by Stefan Ruzowitzky, written by Zach Dean and starring Eric Bana, Olivia Wilde, and Charlie Hunnam.
</item 14>

<item 15>
Deadfall (1993 film)
Deadfall is a 1993 crime drama film directed by Christopher Coppola.

 Coppola co-wrote the script with Nick Vallelonga.

 The film stars Michael Biehn, Nicolas Cage, Charlie Sheen, James Coburn, and Peter Fonda.

 It is also the prime influence on the song 'Deadfall', written by the American hardcore punk band Snot.

 A prequel/sequel, "Arsenal", starring Nicolas Cage as his character Eddie King, was released in 2017.
</item 15>

<item 16>
Richard Farnsworth
Richard W. Farnsworth (September 1, 1920 – October 6, 2000) was an American actor and stuntman.

 He is best known for his performances in "The Grey Fox" (1982), for which he received a Golden Globe Award nomination, "Anne of Green Gables" (1985), "Misery"
(1990), and "The Straight Story" (1999), for which he received a nomination for the Academy Award for Best Actor.

 His sudden death followed a long struggle with prostate cancer.
</item 16>

<item 17>
Apocalypse Now
Apocalypse Now is a 1979 American epic war film directed, produced, and co-written by Francis Ford Coppola.

 It was co-written by John Milius with narration written by Michael Herr.

 It stars Marlon Brando, Robert Duvall, Martin Sheen, Frederic Forrest, Albert Hall, Sam Bottoms, Larry Fishburne, and Dennis Hopper.

 The screenplay, written by Milius, adapts the story of Joseph Conrad's novella "Heart of Darkness", changing its setting from late nineteenth-century Congo to
the Vietnam War.

 It draws from Herr's "Dispatches" and Werner Herzog's "Aguirre, the Wrath of God" (1972).

 The film revolves around Captain Benjamin L. Willard (Sheen) on a secret mission to assassinate Colonel Kurtz, a renegade who is presumed insane.
</item 17>

<item 18>
Remember the Titans
Remember the Titans is a 2000 American sports film produced by Jerry Bruckheimer and directed by Boaz Yakin.

 The screenplay, written by Gregory Allen Howard, is based on the true story of African-American coach Herman Boone, portrayed by Denzel Washington, and his
attempt to integrate the T. C. Williams High School football team in Alexandria, Virginia, in 1971.

 Will Patton portrays Bill Yoast, Boone's assistant coach.

 Real-life athletes Gerry Bertier and Julius Campbell are portrayed by Ryan Hurst and Wood Harris, respectively.
</item 18>

<item 19>
Contraband (2012 film)
Contraband is a 2012 American crime thriller film directed by Baltasar Kormákur, starring Mark Wahlberg, Kate Beckinsale, Ben Foster, Caleb Landry Jones,
Giovanni Ribisi, Lukas Haas, Diego Luna and J. K. Simmons.

 The film is a remake of the 2008 Icelandic film "Reykjavík-Rotterdam" which Baltasar Kormákur starred in.

 It was released on January 13, 2012 in the United States by Universal Pictures.
</item 19>

<item 20>
Baltasar Kormákur
Baltasar Kormákur Samper (born 27 February 1966) is an Icelandic actor, theater and film director, and film producer.

 He is best known for directing the films "101 Reykjavík", "Hafið", "A Little Trip to Heaven" (starring Julia Stiles and Forest Whitaker), a film based on the
book "Mýrin" "(Jar City)" by Arnaldur Indriðason, "Contraband", "2 Guns" (starring Mark Wahlberg and Denzel Washington) and "Everest".

 His father is the Spanish painter Baltasar Samper and actor Baltasar Breki Samper is his son.
</item 20>
=== END ITEM id=6e3b8186bd05e70c ===
