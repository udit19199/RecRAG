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

This file has 4 items.

=== ITEM id=7ab7630329348e57 ===
Gold sentences and facts:
Sentence 0: Basie Meets Bond is a 1966 album by Count Basie and his orchestra.
  Fact 0.0: Basie Meets Bond is a 1966 album.
  Fact 0.1: Basie Meets Bond is an album by Count Basie.
  Fact 0.2: Basie Meets Bond is an album by Count Basie and his orchestra.
Sentence 1:  The album is a collection of musical pieces from the first four James Bond films; "Dr No", "From Russia with Love", "Goldfinger" and "Thunderball".
  Fact 1.0: The album is a collection of musical pieces.
  Fact 1.1: The album's musical pieces come from the first four James Bond films.
  Fact 1.2: The first four James Bond films include Dr No.
  Fact 1.3: The first four James Bond films include From Russia with Love.
  Fact 1.4: The first four James Bond films include Goldfinger.
  Fact 1.5: The first four James Bond films include Thunderball.
Sentence 2: William James "Count" Basie (August 21, 1904 – April 26, 1984) was an American jazz pianist, organist, bandleader, and composer.
  Fact 2.0: William James 'Count' Basie lived from August 21, 1904 to April 26, 1984.
  Fact 2.1: Count Basie was an American jazz pianist.
  Fact 2.2: Count Basie was an American organist.
  Fact 2.3: Count Basie was an American bandleader.
  Fact 2.4: Count Basie was an American composer.

Retrieved items:
<item 1>
The entries cover diverse music milestones: Marc Ribot’s 2005 Albert Ayler tribute, *Spiritual Unity*; comic duo Collins & Harlan, whose 1916 recording helped
introduce “jas,” precursor to “jazz”; and reggae singer Cedric Myton, a Royal Rasses and Congos member whose voice features on *Humanity* and *Heart of the
Congos*. They also describe early Dean Martin, Chico Hamilton, Shelly Manne, and Maynard
</item 1>

<item 2>
Basie Meets Bond
Basie Meets Bond is a 1966 album by Count Basie and his orchestra.

 The album is a collection of musical pieces from the first four James Bond films; "Dr No", "From Russia with Love", "Goldfinger" and "Thunderball".

 The album was Basie's first for United Records, and was produced by Teddy Reig.
</item 2>

<item 3>
Count Basie
William James "Count" Basie (August 21, 1904 – April 26, 1984) was an American jazz pianist, organist, bandleader, and composer.

 His mother taught him to play the piano and he started performing in his teens.

 Dropping out of school, he learned to operate lights for vaudeville and to improvise accompaniment for silent films at a local movie theater in his home town
of Red Bank, New Jersey.

 By age 16, he increasingly played jazz piano at parties, resorts and other venues.

 In 1924, he went to Harlem, where his performing career expanded; he toured with groups to the major jazz cities of Chicago, St. Louis and Kansas City.

 In 1929 he joined Bennie Moten's band in Kansas City, and played with them until Moten's death in 1935.
</item 3>

<item 4>
Basie (album)
Basie (reissued as The Band of Distinction) is an album by pianist/bandleader Count Basie recorded in 1954 and originally released on the Clef label.

 the album should not be confused with Basie's 1958 album which became known as "The Atomic Mr. Basie".
</item 4>

<item 5>
Basie's Beatle Bag
Basie's Beatle Bag is a 1966 studio album by Count Basie and his orchestra, arranged by Chico O'Farrill.

 Basie released a second album of Beatles songs, "Basie on the Beatles", in 1969.
</item 5>

<item 6>
Count Basie/Sarah Vaughan
Count Basie/Sarah Vaughan is a 1961 album by American jazz singer Sarah Vaughan, accompanied by the Count Basie Orchestra, with arrangements by Frank Foster,
Thad Jones and Ernie Wilkins.

 According to James Gavin's liner notes to the 1996 CD release, Basie himself does not perform on any of the tracks.
</item 6>

<item 7>
Danny Elfman’s score for Tim Burton’s 1989 Batman, starring Michael Keaton and Jack Nicholson, was unusually released as a separate album; its iconic theme
later influenced the 1992 animated series and theme-park attractions. Prince’s Batman soundtrack album, released June 20, 1989, topped the Billboard chart for
six weeks and sold over 11 million copies. Other entries cover Yann Tiersen’s 2008 Tabarly soundtrack; Australian composer Bruce Rowland and
</item 7>

<item 8>
Batman (score)
Batman: Original Motion Picture Score is the score album for the 1989 film "Batman" by Danny Elfman.

 According to the "Batman" DVD Special Edition, Elfman said that producer Jon Peters was not sure about him as a composer until Tim Burton made him play the
main titles.

 Elfman admitted he was stunned when Peters announced that the score would be released on its own album, as releasing a separate score album for a film was
something that was rarely done in the 1980s.

 Elfman's "The Batman Theme" went on to become an iconic piece.

 It served as the basis for the theme music of "", which premiered in 1992, although this was later changed.

 Some parts of the Elfman score are also heard in "", "" and "".

 Parts are also played in the queue, and on the station platform of Batman the Ride at various Six Flags theme parks.
</item 8>

<item 9>
The entries cover American and British films from 1917–1950, spanning silent adventures, Westerns, musicals, comedies, mysteries, dramas, and film noir. Notable
works include *The Razor’s Edge*, *The Little Foxes*, *The Big House*, and *The Sea Beast*, a commercially successful *Moby-Dick* adaptation with a happy
ending. Directors featured include Arthur Lubin, Millard Webb, Lowell Sherman, Alan Crosland, and Elmer Cl
</item 9>

<item 10>
The Atomic Mr. Basie
The Atomic Mr. Basie (originally called Basie, also known as E=MC and reissued in 1994 as The Complete Atomic Basie) is a 1958 album by Count Basie and his
orchestra.

 The album is one of Basie's most famous and is critically acclaimed.

 Allmusic gave it 5 stars, reviewer Bruce Eder saying "it took Basie's core audience and a lot of other people by surprise, as a bold, forward-looking statement
within the context of a big-band recording."

 It is included in the book "1001 Albums You Must Hear Before You Die", Will Fulford-Jones calling it "Basie's last great record."

 According to the 2015 site update of Acclaimed Music, it is the 6th most critically acclaimed album of 1958, the 25th most acclaimed of the 1950s, and the
837th most acclaimed of all time, based on an aggregation of hundreds of critics' lists from around the world.
</item 10>

<item 11>
One O'Clock Jump
"One O'Clock Jump" is a jazz standard, a 12-bar blues instrumental, written by Count Basie in 1937.

 The melody derived from band members' riffs--Basie rarely wrote down musical ideas, so Eddie Durham and Buster Smith helped him crystallize his ideas.

 The original 1937 recording of the tune by Basie and his band is noted for the saxophone work of Herschel Evans and Lester Young, trumpet by Buck Clayton,
Walter Page on bass and Basie himself on piano.
</item 11>

<item 12>
The entries span silent-era shorts and dramas through 1979, chiefly American and British comedies, musicals, and romances. They include early trick effects
(*The X-Rays*), Buster Keaton’s *Three Ages*, and films starring George Formby, Gracie Fields, Fred Astaire, Audrey Hepburn, Elvis Presley, Groucho Marx, and
others. Directors include Monty Banks, Elmer Clifton, Ralph Smart, and Alan Crosland. Several films adapt
</item 12>

<item 13>
Jack Johnson (album)
Jack Johnson, later reissued as A Tribute to Jack Johnson, is a 1971 studio album and soundtrack by American jazz trumpeter, composer, and bandleader Miles
Davis.

 In 1970, Davis was asked by Bill Cayton to record music for his documentary of the same name on the life of boxer Jack Johnson.

 Johnson's saga resonated personally with Davis, who wrote in the album's liner notes of Johnson's mastery as a boxer, his affinity for fast cars, jazz,
clothes, and beautiful women, his unreconstructed blackness, and his threatening image to white men.

 This was the second film score he had composed, after "Ascenseur pour l'échafaud" in 1957.
</item 13>

<item 14>
Count Basie at Newport
Count Basie at Newport is a live album by jazz musician Count Basie and his orchestra.

 It was originally issued as Verve MGV 8243 and included only the tracks 1-8 and 13.

 Tracks 9-12 originally included in "Count Basie & Joe Williams/Dizzy Gillespie & Mary Lou Williams at Newport" (Verve MGV 8244).
</item 14>

<item 15>
Jimmy Bryant (singer)
James Howard Bryant (born June 2, 1929) is a singer, arranger and composer.

 He is most well known for providing the singing voice of Tony (played onscreen by Richard Beymer) in the 1961 film musical "West Side Story".

 While he received no screen credit, he states that Beymer was "a nice guy, and every time he did an interview he would mention my name."

 He also sang for James Fox in the 1967 film musical "Thoroughly Modern Millie", and sang in "The Telephone Hour" number in "Bye Bye Birdie".

 He also sang in the group that performed the theme song of the TV series "Batman".
</item 15>

<item 16>
Basie on the Beatles
Basie on the Beatles is an album by pianist and bandleader Count Basie featuring performances recorded in late 1969 and released on the short-lived Happy Tiger
label.

 It was Basie's second album of Beatles' compositions following 1966's "Basie's Beatle Bag" and featured liner notes by Ringo Starr.
</item 16>

<item 17>
The material surveys jazz musicians, styles, songs, and albums. Vince Guaraldi composed music for Peanuts and had a hit with “Cast Your Fate to the Wind.” Count
Basie’s career and recordings are covered, including “One O’Clock Jump,” The Atomic Mr. Basie, and Beatles- and Bond-themed albums. Other profiles include Miles
Davis, Don Ellis, Thad Jones, Louis Smith, blues and boogie-woogie pianists, and jazz fusion’s late-196
</item 17>

<item 18>
Basie Jazz
Basie Jazz is an album by pianist/bandleader Count Basie recorded in 1952 and released on the Clef label in 1954.

 Selections from this album were also released on the 1956 Clef LPs "The Swinging Count!

" and "Basie Rides Again!

".
</item 18>

<item 19>
Marc Blitzstein
Blitzstein also composed music for films, such as "Surf and Seaweed" (1931) and "The Spanish Earth" (1937), and he contributed two songs to the original 1960
production of Hellman's play "Toys in the Attic".
</item 19>

<item 20>
The entries cover silent-era films through 1979, especially American and British comedies, musicals, and romances, featuring performers such as Buster Keaton,
Fred Astaire, Audrey Hepburn, and Elvis Presley. They also profile Sydney singer-songwriter Leah Flanagan and Leo’s Tavern, which helped launch Moya Brennan,
Enya, and Clannad. Theatre, film, and literary subjects include Boucicault’s *The Colleen Bawn*, directors Jules Wright
</item 20>
=== END ITEM id=7ab7630329348e57 ===

=== ITEM id=e1797a18d9dc4b68 ===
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
the Second reflected Romanticism characterized by enthusiasm , emotion , and an appeal to the super-natural . It rejected the skepticism , deism , and
rationalism left over from the Enlightenment . At about the same time , similar movements flourished in Europe . Pietism was sweeping German countries .
Evangelicalism was waxing strong in England . The Second Great Awakening occurred in several episodes and over different denominations ; however , the revivals
were very similar . As the most effective form of evangelizing during this period , revival meetings cut across geographical boundaries , and the movement
quickly spread throughout Kentucky , Tennessee and southern Ohio . Each denomination had assets that allowed it to thrive on the frontier . The Methodists had
an efficient organization that depended on itinerant ministers , known as circuit riders , who sought out people in remote frontier locations . The circuit
riders came from among the common people , which helped them establish rapport with the frontier families they hoped to convert . Theology ( edit ) Main article
: Postmillennialism Postmillennialism theology dominated American Protestantism in the first half of the 19th century .
</item 1>

<item 2>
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
</item 2>

<item 3>
Second Great Awakening
JSTOR 3163469 . Bratt , James D. `` Religious Anti-revivalism in Antebellum America '' , Journal of the Early Republic ( 2004 ) 24 ( 1 ) : 65 -- 106 . ISSN 0275
- 1275 . JSTOR 4141423 . Brown , Kenneth O. Holy Ground ; a Study on the American Camp Meeting . Garland Publishing , Inc. , ( 1992 ) . Brown , Kenneth O. Holy
Ground , Too , the Camp Meeting Family Tree . Hazleton : Holiness Archives , ( 1997 ) . Bruce , Dickson D. , Jr . And They All Sang Hallelujah : Plain Folk Camp
- Meeting Religion , 1800 -- 1845 ( 1974 ) Butler , Jon . Awash in a Sea of Faith : Christianizing the American People . 1990 . Carwardine , Richard J.
Evangelicals and Politics in Antebellum America . Yale University Press , 1993 . Carwardine , Richard J.
</item 3>

<item 4>
Second Great Awakening
The name refers to belief in the soon Second Advent of Jesus ( popularly known as the Second coming ) and resulted in several major religious denominations ,
including Seventh - day Adventists and Advent Christians .
</item 4>

<item 5>
Second Great Awakening
West ( edit ) Main article : Revival of 1800 In the newly settled frontier regions , the revival was implemented through camp meetings . These often provided
the first encounter for some settlers with organized religion , and they were important as social venues . The camp meeting was a religious service of several
days ' length with preachers . Settlers in thinly populated areas gathered at the camp meeting for fellowship as well as worship . The sheer exhilaration of
participating in a religious revival with crowds of hundreds and perhaps thousands of people inspired the dancing , shouting , and singing associated with these
events . The revivals followed an arc of great emotional power , with an emphasis of the individual 's sins and need to turn to Christ , restored by a sense of
personal salvation . Upon their return home , most converts joined or created small local churches , which grew rapidly . The Second Great Awakening marked a
religious transition in society in America . Many Americans from the Calvinist sect emphasized man 's inability to save themselves and that their only way to be
saved was from grace from God . The Revival of 1800 in Logan County , Kentucky , began as a traditional Presbyterian sacramental occasion .
</item 5>

<item 6>
Second Great Awakening
Second Great Awakening - wikipedia Second Great Awakening Jump to : navigation , search An engraving of a Methodist camp meeting in 1819 ( Library of Congress )
. Great Awakening First ( c. 1730 -- 1755 ) Second ( c. 1790 -- 1840 ) Third ( c. 1855 -- 1900 ) Fourth ( c. 1960 -- 1980 ) The Second Great Awakening was a
Protestant religious revival during the early 19th century in the United States . The movement began around 1790 , gained momentum by 1800 and , after 1820 ,
membership rose rapidly among Baptist and Methodist congregations whose preachers led the movement . It was past its peak by the late 1850s . The Second Great
Awakening reflected Romanticism characterized by enthusiasm , emotion , and an appeal to the super-natural . It rejected the skeptical rationalism and deism of
the Enlightenment . The revivals enrolled millions of new members in existing evangelical denominations and led to the formation of new denominations . Many
converts believed that the Awakening heralded a new millennial age .
</item 6>

<item 7>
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
</item 7>

<item 8>
Second Great Awakening
40 , p. 265 - 298 Jump up ^ Daniel Walker Howe , `` The Evangelical Movement and Political Culture in the North During the Second Party System '' , The Journal
of American History 77 , no . 4 ( March 1991 ) , p. 1218 and 1237 . Further reading ( edit ) Abzug , Robert H. Cosmos Crumbling : American Reform and the
Religious Imagination ( 1994 ) ( ISBN 0 - 195 - 04568 - 8 ) Ahlstrom , Sydney . A Religious History of the American People ( 1972 ) ( ISBN 0 - 385 - 11164 - 9 )
Billington , Ray A . The Protestant Crusade . New York : The Macmillan Company , 1938 . Birdsall , Richard D . `` The Second Great Awakening and the New England
Social Order '' , Church History 39 ( 1970 ) : 345 -- 364 . JSTOR 3163469 . Bratt , James D.
</item 8>

<item 9>
Second Great Awakening
Yale University Press , 1993 . Carwardine , Richard J. `` The Second Great Awakening in the Urban Centers : An Examination of Methodism and the ' New Measures '
'' , Journal of American History 59 ( 1972 ) : 327 -- 340 . JSTOR 1890193 . doi : 10.2307 / 1890193 . Cott , Nancy F. `` Young Women in the Second Great
Awakening in New England , '' Feminist Studies , ( 1975 ) , 3 # 1 pp. 15 -- 29 . JSTOR 3518952 . doi : 10.2307 / 3518952 Cross , Whitney , R . The Burned - Over
District : The Social and Intellectual History of Enthusiastic Religion in Western New York , 1800 -- 1850 , ( 1950 ) . Foster , Charles I. An Errand of Mercy :
The Evangelical United Front , 1790 -- 1837 , ( University of North Carolina Press , 1960 ) Hambrick - Stowe , Charles .
</item 9>

<item 10>
Second Great Awakening
See Uncommon Christian Ministries Long , Kimberly Bracken . `` The Communion Sermons of James Mcgready : Sacramental Theology and Scots - Irish Piety on the
Kentucky Frontier '' , Journal of Presbyterian History , 2002 80 ( 1 ) : 3 -- 16 . ISSN 0022 - 3883 . JSTOR 23336302 . Loveland Anne C. Southern Evangelicals
and the Social Order , 1800 -- 1860 , ( 1980 ) McLoughlin William G. Modern Revivalism , 1959 . McLoughlin William G. Revivals , Awakenings , and Reform : An
Essay on Religion and Social Change in America , 1607 -- 1977 , 1978 . Marsden , George M. The Evangelical Mind and the New School Presbyterian Experience : A
Case Study of Thought and Theology in Nineteenth - Century America ( 1970 ) . Meyer , Neil . `` Falling for the Lord : Shame , Revivalism , and the Origins of
the Second Great Awakening . ''
</item 10>

<item 11>
Second Great Awakening
The Restoration Movement began during , and was greatly influenced by , the Second Great Awakening . While the leaders of one of the two primary groups making
up this movement , Thomas Campbell and Alexander Campbell , resisted what they saw as the spiritual manipulation of the camp meetings , the revivals contributed
to the development of the other major branch , led by Barton W. Stone . The Southern phase of the Awakening `` was an important matrix of Barton Stone 's reform
movement '' and shaped the evangelistic techniques used by both Stone and the Campbells . Culture and society ( edit ) Efforts to apply Christian teaching to
the resolution of social problems presaged the Social Gospel of the late 19th century . Converts were taught that to achieve salvation they needed not just to
repent personal sin but also work for the moral perfection of society , which meant eradicating sin in all its forms . Thus , evangelical converts were leading
figures in a variety of 19th century reform movements . Congregationalists set up missionary societies to evangelize the western territory of the northern tier
. Members of these groups acted as apostles for the faith , and also as educators and exponents of northeastern urban culture .
</item 11>

<item 12>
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
</item 12>

<item 13>
Second Great Awakening
They were committed to individuals ' achieving a personal relationship with Christ . Churches with roots in this movement include the Churches of Christ ,
Christian Church ( Disciples of Christ ) , and the Evangelical Christian Church in Canada Church membership soars ( edit ) 1839 Methodist camp meeting The
Methodist circuit riders and local Baptist preachers made enormous gains ; to a lesser extent the Presbyterians gained members , particularly with the
Cumberland Presbyterian Church in sparsely settled areas . As a result , the numerical strength of the Baptists and Methodists rose relative to that of the
denominations dominant in the colonial period -- the Anglicans , Presbyterians , Congregationalists . Among the new denominations that grew from the religious
ferment of the Second Great Awakening are the Churches of Christ , Christian Church ( Disciples of Christ ) , the Seventh - day Adventist Church , and the
Evangelical Christian Church in Canada . The converts during the Second Great Awakening were predominantly female . A 1932 source estimated at least three
female converts to every two male converts between 1798 and 1826 . Young people ( those under 25 ) also converted in greater numbers , and were the first to
convert .
</item 13>

<item 14>
Second Great Awakening
While Protestant religion had previously played an important role on the American political scene , the Second Great Awakening strengthened the role it would
play . See also ( edit ) Baptist portal Methodism portal Calvinism portal Seventh - day Adventist Church portal Latter Day Saints portal LDS Church portal
Advent Christian Church Christian revival Christianity in the 19th century The Church of Jesus Christ of Latter - day Saints Cumberland Presbyterian Church
Ethnocultural politics in the United States Holiness movement Restoration Movement Seventh - day Adventist Church References ( edit ) ^ Jump up to : Timothy L.
Smith , Revivalism and Social Reform : American Protestantism on the Eve of the Civil War ( 1957 ) . Jump up ^ Heyrman , Christine Leigh . `` The First Great
Awakening '' . Divining America , TeacherServe . National Humanities Center . Jump up ^ Henry B. Clark ( 1982 ) . Freedom of Religion in America : Historical
Roots , Philosophical Concepts , Contemporary Problems . Transaction Publishers . p. 16 . ^ Jump up to : Nancy Cott , `` Young Women in the Second Great
Awakening in New England , '' Feminist Studies , ( 1975 ) , 3 # 1 p.
</item 14>

<item 15>
Second Great Awakening
Orthodoxy Protestantism Catholicism Retrieved from `` https://en.wikipedia.org/w/index.php?title=Second_Great_Awakening&oldid=835146911 '' Categories :
Restoration Movement History of Christianity in the United States Christian revivals Christian terminology 19th - century Protestantism Talk Contents About
Wikipedia Català Čeština Español Esperanto فارسی Français Bahasa Indonesia Italiano Magyar Nederlands 日本 語 Português Simple English Svenska Українська 中文 7 more
Edit links This page was last edited on 6 April 2018 , at 21 : 05 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional
terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation ,
Inc. , a non-profit organization . About Wikipedia
</item 15>

<item 16>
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
</item 16>

<item 17>
Second Great Awakening
Many converts believed that the Awakening heralded a new millennial age . The Second Great Awakening stimulated the establishment of many reform movements
designed to remedy the evils of society before the anticipated Second Coming of Jesus Christ . Historians named the Second Great Awakening in the context of the
First Great Awakening of the 1730s and 1740s and of the Third Great Awakening of the late 1850s to early 1900s . These revivals were part of a much larger
Romantic religious movement that was sweeping across Europe at the time , mainly throughout England , Scotland , and Germany .
</item 17>

<item 18>
Second Great Awakening
JSTOR 25056853 . Griffin , Clifford S. `` Religious Benevolence as Social Control , 1815 -- 1860 '' , The Mississippi Valley Historical Review , ( 1957 ) 44 # 3
pp. 423 -- 444 . JSTOR 1887019 . doi : 10.2307 / 1887019 . Mathews , Donald G . `` The Second Great Awakening as an organizing process , 1780 -- 1830 : An
hypothesis '' . American Quarterly ( 1969 ) : 23 -- 43 . JSTOR 2710771 . doi : 10.2307 / 2710771 . Shiels , Richard D . `` The Second Great Awakening in
Connecticut : Critique of the Traditional Interpretation '' , Church History 49 ( 1980 ) : 401 -- 415 . JSTOR 3164815 . Varel , David A . `` The Historiography
of the Second Great Awakening and the Problem of Historical Causation , 1945 -- 2005 '' .
</item 18>

<item 19>
Second Great Awakening
Charles G. Finney and the Spirit of American Evangelicalism. ( 1996 ) . Hankins , Barry . The Second Great Awakening and the Transcendentalists . Greenwood ,
2004 . Hatch , Nathan O . The Democratization of American Christianity ( 1989 ) . Heyrman , Christine Leigh . Southern Cross : The Beginnings of the Bible Belt
( 1997 ) . Johnson , Charles A . `` The Frontier Camp Meeting : Contemporary and Historical Appraisals , 1805 -- 1840 '' , The Mississippi Valley Historical
Review ( 1950 ) 37 # 1 pp. 91 -- 110 . JSTOR 1888756 . doi : 10.2307 / 1888756 . Kyle , I. Francis , III . An Uncommon Christian : James Brainerd Taylor ,
Forgotten Evangelist in America 's Second Great Awakening ( 2008 ) . See Uncommon Christian Ministries Long , Kimberly Bracken .
</item 19>

<item 20>
Second Great Awakening
Contents ( hide ) 1 Spread of revivals 1.1 Background 1.2 Theology 1.3 Burned - over district 1.4 West and Tidewater South 1.5 West 1.6 Church membership soars
2 Subgroups 2.1 Adventism 2.2 Holiness movement 2.3 Restoration Movement 3 Culture and society 4 Slaves and free Africans 5 Women 6 Prominent figures 7
Political implications 8 See also 9 References 10 Further reading 10.1 Historiography Spread of revivals ( edit ) Part of a series on Baptists Background ( show
) Christianity Protestantism Puritanism Anabaptism Doctrine ( show ) Priesthood of all believers Individual soul liberty Separation of church and state Sola
scriptura Congregationalism Ordinances Offices Confessions Key figures ( show ) John Smyth Thomas Helwys Roger Williams John Clarke John Bunyan Shubal Stearns
Andrew Fuller Charles Spurgeon D.N. Jackson James Robinson Graves William Bullein Johnson William Carey Luther Rice Martin Luther King Jr .
</item 20>
=== END ITEM id=e1797a18d9dc4b68 ===

=== ITEM id=1f7f642b0264cc9e ===
Gold sentences and facts:
Sentence 0: Top 20 rankings as of 16 October 2017 Rank Change Team Points Germany 1631 Brazil 1619 Portugal 1446 Argentina 1445 5 Belgium 1333 6 Poland 1323 7 France 1226 8 Spain 1218 9 Chile 1173 10 Peru 1160 11 Switzerland 1134 12 England 1116 13 Colombia 1095 14 Wales 1072 15 Italy 1066 16 Mexico 1060 17 Uruguay 1034 18 Croatia 1013 19 7 Denmark 1001 20 9 Netherlands 931 * Change from 14 September 2017 Complete rankings at FIFA.com
  Fact 0.0: The top 20 rankings are as of 16 October 2017.
  Fact 0.1: Germany is ranked 1 with 1631 points.
  Fact 0.2: Brazil is ranked 2 with 1619 points.
  Fact 0.3: Portugal is ranked 3 with 1446 points.
  Fact 0.4: Argentina is ranked 4 with 1445 points.
  Fact 0.5: Belgium is ranked 5 with 1333 points.
  Fact 0.6: Poland is ranked 6 with 1323 points.
  Fact 0.7: France is ranked 7 with 1226 points.
  Fact 0.8: Spain is ranked 8 with 1218 points.
  Fact 0.9: Chile is ranked 9 with 1173 points.
  Fact 0.10: Peru is ranked 10 with 1160 points.
  Fact 0.11: Switzerland is ranked 11 with 1134 points.
  Fact 0.12: England is ranked 12 with 1116 points.
  Fact 0.13: Colombia is ranked 13 with 1095 points.
  Fact 0.14: Wales is ranked 14 with 1072 points.
  Fact 0.15: Italy is ranked 15 with 1066 points.
  Fact 0.16: Mexico is ranked 16 with 1060 points.
  Fact 0.17: Uruguay is ranked 17 with 1034 points.
  Fact 0.18: Croatia is ranked 18 with 1013 points.
  Fact 0.19: Denmark is ranked 19 with 1001 points and has a rank change of 7.
  Fact 0.20: Netherlands is ranked 20 with 931 points and has a rank change of 9.
  Fact 0.21: The rank changes are measured from 14 September 2017.
  Fact 0.22: The complete rankings are available at FIFA.com.

Retrieved items:
<item 1>
FIFA World Rankings
Rank leaders ( edit ) FIFA World Ranking Leaders When the system was introduced , Germany débuted as the top - ranked team following their extended period of
dominance in which they had reached the three previous FIFA World Cup finals , winning one of them . Brazil took the lead in the run up to the 1994 FIFA World
Cup after winning eight and losing only one of nine qualification matches , while on the way scoring twenty goals and conceding just four . Italy then led for a
short time on the back of their own equally successful World Cup qualifying campaign , after which the top place was re-claimed by Germany . Brazil 's success
in their lengthy qualifying campaign returned them to the lead for a brief period . Germany led again during the 1994 World Cup , until Brazil 's victory in
that competition gave them a large lead that would stand up for nearly seven years , until they were surpassed by a strong France team that captured both the
1998 FIFA World Cup and the 2000 European Football Championship .
</item 1>

<item 2>
FIFA World Rankings
Archived from the original on 25 December 2011 . Retrieved 13 April 2011 . Jump up ^ `` Olympics -- updated draw procedure , with teams '' . CAFOnline.com .
Confederation of African Football . 12 April 2011 . Retrieved 13 April 2011 . ^ Jump up to : `` The world rankings riddle '' . BBC Sport. 21 December 2000 .
Jump up ^ `` FIFA adapting new world rankings '' ( PDF ) . Associated Press . 2 June 2006 . Retrieved 23 July 2017 . Jump up ^ `` FIFA chief praises IFA 's work
'' . The Jerusalem Post . 29 August 2008 . Archived from the original on 27 April 2011 . Retrieved 13 February 2009 . Blatter was also asked about Israel 's
unrealistic FIFA ranking . Despite failing to qualify for a major tournament in 38 years , the national team is currently ranked number 16 in the world , ahead
of such team as Greece , Sweden and Denmark , and just two places below England .
</item 2>

<item 3>
FIFA World Rankings
The change is perceived to respond to criticisms that the FIFA World Rankings , based upon the previous calculation method in use from January 1999 to June 2006
, did not effectively reflect the relative strengths of the national teams . Alternative systems have been devised , such as the World Football Elo Ratings ,
based on the Elo rating system used in chess and Go , ranking teams . In September 2017 , FIFA announced they were reviewing the ranking system and will decide
after the end of the 2018 FIFA World Cup qualification if any changes are to be made to improve the ranking .
</item 3>

<item 4>
FIFA World Rankings
In July 2014 , Germany took over the lead once again , having won the 2014 FIFA World Cup . In July 2015 , Argentina reached the top spot for the first time
since 2008 , after reaching both the 2014 FIFA World Cup Final , as well as the 2015 Copa America Final . In November 2015 , Belgium became the leader in the
FIFA rankings for the first time , after topping their Euro 2016 qualifying group . Belgium led the rankings until April 2016 , when Argentina returned to the
top . On April 6 , 2017 , Brazil returned to the No. 1 spot for the first time since just prior to the 2010 World Cup , but Germany regained the top spot in
July after winning the Confederations Cup . Uses of the rankings ( edit ) The rankings are used by FIFA to rank the progression and current ability of the
national football teams of its member nations , and claims that they create `` a reliable measure for comparing national A-teams '' . They are used as part of
the calculation , or the entire grounds to seed competitions .
</item 4>

<item 5>
FIFA World Rankings
Current calculation method ( edit ) After the 2006 FIFA World Cup , a revised calculation procedure for the FIFA rankings was introduced , with a significantly
simplified procedure . The new rankings were compiled in response to criticism from the media . Meetings were attended by FIFA staff and external experts and a
large amount of research was conducted by this group , resulting in the new ranking system . The new system was confirmed in Leipzig on 7 December 2005 by a
committee of FIFA executives . Notable changes include the dropping of the home or away advantage and number of goals from the calculation , and the
simplification of many aspects of the system . The system , like the previous ones , is extremely similar to that of a league , though with changes made to
ensure that it is still representative of the teams ' performance despite playing differing numbers of matches per annum , and the differing strength of
opposition that teams have to face . The factors taken into account are as follows : Match result Match status Opposition strength Regional strength Teams '
actual scores are a result of the average points gained over each calendar year ; matches from the previous four years are considered , with more weight being
given to recent ones .
</item 5>

<item 6>
FIFA World Rankings
Jump up ^ `` Belgium and Turkey claim awards , Hungary return '' . fifa.com. 3 December 2015 . Archived from the original on 21 July 2016 . Retrieved 15
December 2015 . Jump up ^ `` Argentina and France take Ranking awards '' . fifa.com. 22 December 2016 . Archived from the original on 22 December 2016 .
Retrieved 12 December 2016 . Jump up ^ Men 's Ranking Procedure on the FIFA website External links ( edit ) FIFA World Ranking FIFA rankings : A Guide to the
very first ' 93 revision ( RSSSF ) How the FIFA men 's rankings are calculated Interactive world map of the FIFA rankings FIFA History of FIFA FIFA Anthem FIFA
Congress FIFA Council FIFA Ethics Committee FIFA headquarters Football at the Summer Olympics List of football federations International Football Association
Board Timeline of association football Football codes Association football Beach soccer Futsal Confederations AFC CAF CONCACAF CONMEBOL OFC UEFA Men 's
tournaments FIFA World Cup FIFA Confederations Cup FIFA U-20 World Cup FIFA U-17 World Cup FIFA Club World Cup FIFA Futsal World Cup FIFA Beach Soccer World Cup
Blue Stars /
</item 6>

<item 7>
FIFA World Rankings
Contents ( hide ) 1 History 1.1 1993 -- 1998 calculation method 1.2 1999 ranking system update 1.3 1999 -- 2006 calculation method 1.4 2006 ranking system
update 2 Rank leaders 3 Uses of the rankings 4 Criticism 5 Current calculation method 5.1 International `` A '' matches 5.2 Win , draw or defeat 5.3 Match
status 5.4 Opponent strength 5.5 Regional strength 5.6 Assessment period 5.7 Ranking formula 5.8 Examples 6 Awards 6.1 Team of the Year 6.1. 1 Performances by
countries 6.2 Best Mover of the Year 7 Ranking schedule 8 See also 9 Notes and references 10 External links History ( edit ) In December 1992 , FIFA first
published a listing in rank order of its member associations to provide a basis for comparison of the relative strengths of these teams . From the following
August , this list was more frequently updated , to be published most months .
</item 7>

<item 8>
FIFA World Rankings
Retrieved 28 March 2008 . Jump up ^ `` Women 's World Ranking Procedure '' . FIFA . Retrieved 28 March 2008 . Jump up ^ `` Great expectations '' . FIFA. 17 May
2006 . Archived from the original on 12 June 2008 . Retrieved 28 March 2008 . Jump up ^ `` FIFA Ranking : Netherlands dethrone Spain '' .
Football-Rankings.info. 12 August 2011 . Retrieved 24 August 2011 . Jump up ^ `` Brazil back on top of FIFA Ranking , Netherlands slump to record low '' . ESPN
. 29 March 2017 . Retrieved 29 March 2017 . Jump up ^ `` Fifa rankings : Northern Ireland reach highest point as Germany lead the way '' . BBC news . 6 July
2017 . Retrieved 8 July 2017 . Jump up ^ `` FIFA Organising Committee approves Final Draw procedure '' . FIFA. 2 December 2009 . Archived from the original on
25 December 2011 .
</item 8>

<item 9>
FIFA World Rankings
Jump up ^ `` Soccer : Quirky FIFA rankings system sees Israel climb to # 15 '' . The Jerusalem Post . 13 November 2008 . Archived from the original on 16
November 2008 . Retrieved 13 February 2009 . Israel continued its baffling rise up the FIFA rankings on Wednesday , climbing one more position to a best - ever
15th in the world . Amazingly , the national team , which has n't reached a major tournament since the 1970 World Cup , is ahead of such teams as Greece ( 18 )
, Nigeria ( 22 ) , Sweden ( 29 ) , Scotland ( 33 ) , Denmark ( 34 ) and the Republic of Ireland ( 36 ) Jump up ^ `` The Last Word : It 's time to get rid of the
FIFA rankings '' . The Jerusalem Post . 14 November 2008 . Archived from the original on 16 November 2008 . Retrieved 13 February 2009 .
</item 9>

<item 10>
FIFA World Rankings
Only matches for the senior men 's national team were included . Separate ranking systems were used for other representative national sides such as women 's and
junior teams , for example the FIFA Women 's World Rankings . The women 's rankings were , and still are , based on a procedure which is a simplified version of
the Football Elo Ratings . 2006 ranking system update ( edit ) FIFA announced that the ranking system would be updated following the 2006 World Cup . The
evaluation period was cut from eight to four years , and a simpler method of calculation is now used to determine rankings . Goals scored and home or away
advantage are no longer taken into account , and other aspects of the calculations , including the importance attributed to different types of match , have been
revised . The first set of revised rankings and the calculation methodology were announced on 12 July 2006 . This change is rooted at least in part in
widespread criticism of the previous ranking system . Many football enthusiasts felt it was inaccurate , especially when compared to other ranking systems and
that it was not sufficiently responsive to changes in the performance of individual teams .
</item 10>

<item 11>
FIFA World Rankings
The teams of the member nations of FIFA , football 's world governing body , are ranked based on their game results with the most successful teams being ranked
highest . The rankings were introduced in December 1992 , and eight teams ( Argentina , Belgium , Brazil , France , Germany , Italy , the Netherlands and Spain
) have held the top position , of which Brazil have spent longest ranked first . A points system is used , with points being awarded based on the results of all
FIFA - recognised full international matches . Under the existing system , rankings are based on a team 's performance over the last four years , with more
recent results and more significant matches being more heavily weighted to help reflect the current competitive state of a team . The ranking system was most
recently revamped after the 2006 World Cup , with the first edition of the new series of rankings issued on 12 July 2006 . The most significant change is that
the rankings are now based on results over the previous four years instead of the previous eight years .
</item 11>

<item 12>
FIFA World Rankings
Travour.com. 1 June 2006 . Archived from the original on 14 June 2006 . Jump up ^ Cummings , Michael . `` FIFA World Rankings Place Brazil 18th , Reinforce
Flawed Nature of System '' . Retrieved 21 May 2013 . Jump up ^ Freitas , Paulo . `` Scolari blames FIFA for Brazil 's poor ranking '' . Retrieved 16 June 2013 .
^ Jump up to : Burnton , Simon ( 17 October 2013 ) . `` With a bit of planning England could have been seeded ahead of the Swiss '' . The Guardian . Retrieved
15 June 2015 . Jump up ^ `` Romania , Wales set to be surprise World Cup top seeds '' . USA Today . Associated Press . 23 July 2015 . Retrieved 29 July 2015 .
Romania took advice from a consultant who decoded some mysteries of a ranking system used by FIFA since 1992 . Jump up ^ Gavril , Victor ( 5 July 2015 ) .
</item 12>

<item 13>
FIFA’s men’s rankings order national teams by results in recognized internationals, weighting recent and important matches more heavily over a four-year period;
they help compare teams and seed competitions. Introduced in 1992 and revised in 2006, rankings are usually published monthly. On 16 October 2017, Germany led,
followed by Brazil and Portugal. Eight nations have topped the rankings; Brazil has led longest and won the most Team of the Year awards (12). France held the
top
</item 13>

<item 14>
FIFA World Rankings
From the following August , this list was more frequently updated , to be published most months . Significant changes were implemented in January 1999 and again
in July 2006 , as a reaction to criticisms of the system . Historical records of the rankings , such as listed at FIFA.com , reflect the method of calculation
in use at the time , as the current method has not been applied retrospectively to rankings prior to July 2006 . Membership of FIFA has expanded from 167 to 209
since the rankings began ; all 209 members are currently included in the rankings . 1993 -- 1998 calculation method ( edit ) The ranking formula used from
August 1993 until December 1998 was very simplistic and quickly became noticed for its lack of supporting factors . When the rankings were initially introduced
, a team received one point for a draw or three for a victory in FIFA - recognised matches -- much the same as a traditional league scoring system . This was a
quite simplistic approach , however , and FIFA quickly realised that there were many factors affecting international matches .
</item 14>

<item 15>
FIFA World Rankings
Retrieved 13 February 2009 . So the news this week that Israel has risen another place to number 15 in the latest FIFA rankings , above Mexico ( 25 ) , Nigeria
( 22 ) , the US ( 24 ) and Colombia ( 40 ) , only serves to underline the futility of the ranking system . Jump up ^ `` FIFA Ranking : November 2008 preview (
II ) '' . Football-Rankings.info. 20 October 2008 . Retrieved 13 February 2009 . Israel will improve ( again ! ) their best ever ranking , climbing one place to
15th . With a win ( instead of a draw ) against Latvia they would have been tied for 8th place with Russia . Jump up ^ Alistair Tweedale ( 13 October 2015 ) .
`` Belgium rise to No1 in Fifa world rankings after they beat Israel -- despite playing one tournament in 13 years '' . The Telegraph . Retrieved 14 November
2015 . Jump up ^ `` FIFA Rankings '' . Travour.com. 1 June 2006 .
</item 15>

<item 16>
FIFA World Rankings
FIFA Puskás Award FIFA Women 's World Cup awards FIFA World Coach of the Year FIFA World Cup All - Time Team FIFA World Cup Dream Team FIFA World Cup awards
FIFA World Player of the Year The Best FIFA Football Awards Rankings FIFA World Rankings FIFA World Ranking system ( 1999 -- 2006 ) FIFA Women 's World Rankings
Congresses 51st ( Paris 1998 ) 53rd ( Seoul 2002 ) 61st ( Zürich 2011 ) 65th ( Zürich 2015 ) Extraordinary ( Zürich 2016 ) Corruption `` FIFA 's Dirty Secrets
'' Garcia Report 2015 FIFA corruption case List of banned football officials Others FIFA ( video game series ) List of FIFA country codes FIFA Disciplinary Code
FIFA Fan Fest FIFA Futbol Mundial FIFA eligibility rules FIFA International Match Calendar FIFA International Referees List FIFA Master FIFA Transfer Matching
System FIFA World Cup Trophy Non-FIFA United Passions International association football FIFA Federations Teams Competitions World Cup U-17 U-20 Confederations
Cup Olympics Youth Olympics Universiade World Rankings The Best FIFA Football Awards Timeline of association football Comparison of association football and
futsal Africa CAF -- Africa Cup of Nations U-23
</item 16>

<item 17>
FIFA rankings have faced criticism for producing unrealistic positions: Israel reached 15th in 2008 despite decades without a major-tournament appearance, and
Belgium became No. 1 in 2015 after few recent tournament finals. The 2006 formula change shortened the performance window from eight to four years, but concerns
remain. Hosts that skip qualifying earn fewer points from friendlies; this contributed to 2014 hosts Brazil dropping to a record-low 22nd.
</item 17>

<item 18>
FIFA World Rankings
The perceived flaws in the FIFA system have led to the creation of a number of alternative rankings from football statisticians , including the World Football
Elo Ratings and the rec. sport. soccer Statistics Foundation rankings . The current system has been criticised for being open to abuse . National teams can
maintain a higher average score by playing fewer friendly matches , particularly against weaker opponents . For example , Switzerland were seeded for the 2014
World Cup draw , largely thanks to only playing three friendly matches in the previous year . Switzerland would have reduced their rating if they had played any
more friendlies , as their average score was greater than the maximum possible score from winning a friendly match against the top - ranked nation . Romania
were one of the surprise seeds for the 2018 World Cup preliminary draw after taking advice from a consultant and playing only one friendly in the year before
the draw . Lastly , the use of regional strength multiplier in the ranking determination formula has been accused of further reinforcing and perpetuating the
bias for and against certain regions . FIFA 's use of regional multiplier has been cited as a primary reason why most teams in AFC and CONCACAF have
significantly lower FIFA rankings compared to their Elo rating based rankings .
</item 18>

<item 19>
FIFA World Rankings
FIFA. 24 August 2011 . Archived from the original on 25 September 2011 . Retrieved 26 August 2011 . Jump up ^ Team of the Year Award 2010 Archived 18 December
2010 at the Wayback Machine . on the FIFA website Jump up ^ Best Mover of the Year Archived 20 July 2008 at the Wayback Machine . on the FIFA website Jump up ^
Spain on top and Wales highest climber on the FIFA website Jump up ^ Top Team and the Best Mover of the Year on the FIFA website ( PDF ) Jump up ^ Spain finish
2012 on top , Colombia in fifth . FIFA.com . Retrieved on 12 August 2013 . Jump up ^ `` Spain on top , Ukraine highest climber '' . fifa.com. 19 December 2013 .
Retrieved 19 December 2013 . Jump up ^ `` Germany conquer 2014 , Belgium , Slovakia impress '' . fifa.com. 18 December 2014 . Retrieved 18 December 2014 . Jump
up ^ `` Belgium and Turkey claim awards , Hungary return '' .
</item 19>

<item 20>
FIFA World Rankings
FIFA World rankings - wikipedia FIFA World rankings This is the latest accepted revision , reviewed on 25 October 2017 . Jump to : navigation , search This
article is about the men 's rankings . For the women 's rankings , see FIFA Women 's World Rankings . Top 20 rankings as of 16 October 2017 Rank Change Team
Points Germany 1631 Brazil 1619 Portugal 1446 Argentina 1445 5 Belgium 1333 6 Poland 1323 7 France 1226 8 Spain 1218 9 Chile 1173 10 Peru 1160 11 Switzerland
1134 12 England 1116 13 Colombia 1095 14 Wales 1072 15 Italy 1066 16 Mexico 1060 17 Uruguay 1034 18 Croatia 1013 19 7 Denmark 1001 20 9 Netherlands 931 * Change
from 14 September 2017 Complete rankings at FIFA.com The FIFA World Ranking is a ranking system for men 's national teams in association football , currently
led by Germany .
</item 20>
=== END ITEM id=1f7f642b0264cc9e ===

=== ITEM id=811c8c5497160d02 ===
Gold sentences and facts:
Sentence 0: Psychopsis, abbreviated Psychp in horticultural trade, is a genus of 5 known species of orchids native to northern South America, Central America and Trinidad.
  Fact 0.0: Psychopsis is abbreviated Psychp in horticultural trade.
  Fact 0.1: Psychopsis is a genus of 5 known species of orchids.
  Fact 0.2: Psychopsis orchids are native to northern South America.
  Fact 0.3: Psychopsis orchids are native to Central America.
  Fact 0.4: Psychopsis orchids are native to Trinidad.
Sentence 1: Aubrieta (commonly known as Aubretia) is a genus of about 12 species of flowering plants in the cabbage family Brassicaceae.
  Fact 1.0: Aubrieta is commonly known as Aubretia.
  Fact 1.1: Aubrieta is a genus of about 12 species of flowering plants.
  Fact 1.2: Aubrieta is in the cabbage family Brassicaceae.

Retrieved items:
<item 1>
The text covers several flowering plants. Pterostyrax is a four-species East Asian genus of deciduous shrubs and small trees; P. hispidus grows to 15 m and
bears fragrant white summer flowers. Styrax comprises about 130 shrubs and trees, mostly from Asia; its resin, benzoin, is used in perfume, incense, flavoring,
and medicine. Listed Styrax species are native to Malaysia, Singapore, Vietnam, and Peru;
</item 1>

<item 2>
The entries describe diverse flowering plants and groups, chiefly from Africa. Ice plants (Aizoaceae) include South African Aloinopsis and Conophytum, and
southern African Conicosia, whose wet-opening capsules release tiny seeds. Other genera span many families and regions: African irises and bulbous amaryllids;
Asian toad lilies and Rodgersia; European and North African Coronilla; and aquatic Alismataceae. Vascular plants are defined by xylem
</item 2>

<item 3>
Cassiope
Cassiope is a genus of 9-12 small shrubby species in the family Ericaceae.

 They are native to the Arctic and north temperate montane regions.

 The genus is named after Cassiopeia of Greek mythology.

 Common names, shared with several other similar related genera, include heather and heath.

 They have scale-like leaves lying against the stems, and produce solitary bell-shaped flowers in late spring.

 Though hardy, flowers can be damaged by late frosts.
</item 3>

<item 4>
Butea
Butea is a genus of flowering plants belonging to the pea family, Fabaceae.

 It is sometimes considered to have only two species, "B. monosperma" and "B. superba", or is expanded to include four or five species.
</item 4>

<item 5>
Rapanea
Rapanea is a genus of plant in family Primulaceae.

 It has often been placed in synonymy with "Myrsine", and many species have been moved to "Myrsine".
</item 5>

<item 6>
Phyteuma
Phyteuma is a genus of flowering plants in the family Campanulaceae, native to Europe and Morocco.
</item 6>

<item 7>
Traubiinae
Traubiinae is a subtribe of plants classified under the tribe Hippeastreae.

 It belongs to the subfamily Amaryllidoideae of the Amaryllis family (Amaryllidaceae).
</item 7>

<item 8>
Cassytha
Cassytha is a genus of some two dozen species of obligately parasitic vines in the family Lauraceae.

 Superficially, and in some aspects of their ecology, they closely resemble plants in the unrelated genus "Cuscuta", the dodders.

 When fruit and flowers are absent in the field, the physical resemblance is so close that few people without technical training can tell them apart.

 In this respect and in their ecology the two genera present a spectacular example of convergent evolution.

 In its divergence from habits typical of the Lauraceae, "Cassytha" also presents examples of mosaic evolution
</item 8>

<item 9>
Abrus
Abrus is a genus of flowering plants in the pea family, Fabaceae and the only genus found in the tribe Abreae.

 It contains, 13–18 species, but is best known for a single species, Jequirity ("A. precatorius").

 The highly toxic seeds of that species are used to make jewellery.
</item 9>

<item 10>
Cyrtanthus
Cyrtanthus is a genus of perennial, herbaceous and bulbous plants in the family Amaryllidaceae, subfamily Amaryllidoideae.
</item 10>

<item 11>
Genoplesium
Genoplesium commonly known as midge orchids, is a genus of about 50 species of flowering plants in the orchid family, Orchidaceae and is found in Australia, New
Zealand and New Caledonia.

 Midge orchids are terrestrial herbs with a single leaf at the base of the plant.

 They are similar to orchids in the genus "Prasophyllum" in that plants without flowers have a hollow, onion-like leaf.

 The flowers are small but often scented and attractive to their insect pollinators.

 There is disagreement about which species belong to this genus and some taxonomists suggest that most belong in the genus "Corunastylis".
</item 11>

<item 12>
Arnebia
Arnebia is a genus of flowering plants in the family Boraginaceae.
</item 12>

<item 13>
Hippeastrinae
Hippeastrinae is a subtribe of plants classified under the tribe Hippeastreae.

 It belongs to the subfamily Amaryllidoideae of the Amaryllis family (Amaryllidaceae).
</item 13>

<item 14>
Huernia
The genus Huernia (family Apocynaceae, subfamily Asclepiadoideae) consists of stem succulents from Eastern and Southern Africa, first described as a genus in
1810.

 The flowers are five-lobed, usually somewhat more funnel- or bell-shaped than in the closely related genus "Stapelia", and often striped vividly in contrasting
colours or tones, some glossy, others matt and wrinkled depending on the species concerned.

 To pollinate, the flowers attract flies by emitting a scent similar to that of carrion.

 The genus is considered close to the genera "Stapelia" and "Hoodia".

 The name is in honour of Justin Heurnius (1587–1652) a Dutch missionary who is reputed to have been the first collector of South African Cape plants.

 His name was actually mis-spelt by the collector.
</item 14>

<item 15>
Caryophyllales
Caryophyllales ( ) is an order of flowering plants that includes the cacti, carnations, amaranths, ice plants, beets, and many carnivorous plants.

 Many members are succulent, having fleshy stems or leaves.
</item 15>

<item 16>
Huernia is an African stem-succulent genus whose carrion-scented flowers attract flies. The Asian emerald ash borer devastates ash trees abroad. Oenanthe
javanica is an Asian water vegetable. California botanist Samuel Parish is commemorated by many plant names. Ardisia, Myrsine and Rapanea are Primulaceae
genera; Broughtonia is Caribbean orchids; Stephanocereus Brazilian cacti; Bognera a rare
</item 16>

<item 17>
Aubrieta
Aubrieta (commonly known as Aubretia) is a genus of about 12 species of flowering plants in the cabbage family Brassicaceae.

 The genus is named after Claude Aubriet, a French flower-painter.

 It originates from southern Europe east to central Asia but is now a common garden escape throughout Europe.

 It is a low, spreading plant, hardy, evergreen and perennial, with small violet, pink or white flowers, and inhabits rocks and banks.

 It prefers light, well-drained soil, is tolerant of a wide pH range, and can grow in partial shade or full sun.
</item 17>

<item 18>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 18>

<item 19>
Psychopsis
Psychopsis, abbreviated Psychp in horticultural trade, is a genus of 5 known species of orchids native to northern South America, Central America and Trinidad.

 It was formerly included in the massively paraphyletic "wastebin genus" "Oncidium".

 The genus as a whole is commonly called butterfly orchids, but some species of other orchid genera are also called thus.
</item 19>

<item 20>
Dregea
Dregea is a genus of vines in the Apocynaceae, first described as a genus with this name in 1838.

 It is native to Africa and southern Asia.
</item 20>
=== END ITEM id=811c8c5497160d02 ===
