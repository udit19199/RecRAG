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

=== ITEM id=b404c29412df7964 ===
Gold sentences and facts:
Sentence 0:  He played college football at Hampton University and attended Riverdale High School in Riverdale, Georgia.
  Fact 0.0: He played college football at Hampton University.
  Fact 0.1: He attended Riverdale High School.
  Fact 0.2: Riverdale High School is in Riverdale, Georgia.
Sentence 1: Riverdale is a city in Clayton County, Georgia, United States.
  Fact 1.0: Riverdale is a city.
  Fact 1.1: Riverdale is in Clayton County, Georgia.
  Fact 1.2: Clayton County, Georgia is in the United States.

Retrieved items:
<item 1>
Milford High School (Massachusetts)
Milford High School (also known as MHS) is the secondary school for the district of Milford, Massachusetts, Milford Public Schools.

 It is one choice for Milford students to attend high school.

 Another is Blackstone Valley Regional Vocational Technical High School.

 The principal is Mr. Joshua Otlin.

 The assistant principals are Ms. Sissela Tucker (House A) and Mr. Richard Piergustavo (House B).
</item 1>

<item 2>
Richard Harris (American football)
Richard Drew Harris (January 21, 1948 – July 26, 2011) was an American football defensive end who played seven seasons in the National Football League.

 He was and All-American in 1970 for Grambling and was drafted in the first round (5th overall pick) of the 1971 NFL Draft by the Philadelphia Eagles.

 He was named All-Rookie in 1971, playing defensive end.

 Harris spent seven seasons as a defensive end in the NFL, the first three with the Philadelphia Eagles, the next two with the Chicago Bears and the final two
with the Seattle Seahawks.
</item 2>

<item 3>
Saint Michael the Archangel Church (Monroe, MI)
Saint Michael the Archangel Church (St. Michael Church) is located on the west side of the city of Monroe, Michigan along the River Raisin.

 It is home to 1,200 families and it is one of most important religious institutes in Monroe County.

 It was founded in the year 1852.

 The present building was built from 1866-1867.

 It is in the Archdiocese of Detroit.

 Its current priest is Rev. Phillip Ching.

 When the parish was first established, the mayor of Monroe palatial residence was remodeled as a temporary church.

 It was used as a church on the first floor and on the second it was used for the school.

 Later it would only be used as St. Michael School.

 Then in 1866 the cornerstone for the present church was laid.

 The large 187 foot steeple wasn't added until 1883.

 In 1874 the 3-story rectory was built east of the church.

 In 1918 the parish built the present building of St.
</item 3>

<item 4>
Two Rivers High School (Arkansas)
Two Rivers High School is a public high school for students in grades 7 through 12 located in Ola, Arkansas, United States.

 Two Rivers High School is administered by the Two Rivers School District.

 The Two Rivers High School and school district serves 650 sqmi of rural communities including Ola, Plainview, Rover, and Casa.

 Two Rivers High School is one of four high schools within Yell County and the sole high school administered by the Two Rivers School District.
</item 4>

<item 5>
St. Mary's High School (Manhasset, New York)
Saint Mary's High School is a private Catholic high school in Manhasset, New York.

 St. Mary's parish is part of the Roman Catholic Diocese of Rockville Centre yet the High School serves families of the Roman Catholic Archdiocese of New York,
the Diocese of Brooklyn and the Diocese of Rockville Centre.

 It is located off Northern Boulevard at 51 Clapham Avenue, Manhasset, near the Miracle Mile.

 St. Mary's Men's Varsity Ice Hockey is the all-time leader in State Championships.
</item 5>

<item 6>
Jim O'Brien (American football)
Jim O'Brien (born February 2, 1947) is a former American football placekicker in the National Football League.

 He played for the Baltimore Colts from 1970 to 1972 and the Detroit Lions in 1973.

 He also played wide receiver, catching the bulk of his career passes during the 1972 season while still performing his kicking duties.

 His short career was less than stellar, posting a 55.6 percentage making 60 of 108 field goal attempts.

 His shining moment came in the closing moments of Super Bowl V in January 1971, where he kicked a 32-yard field goal with only five seconds remaining in the
game to break a tie and give the Colts the victory over the Dallas Cowboys 16–13.

 Before kicking the field goal, teammates saw that O'Brien was so nervous, he tried to take some of the artificial turf off the field to figure out the wind,
thinking the field was regular grass.

 Because of his singular moment kicking the Super Bowl-winning field goal, NFL Films named him the #9 "One-Hit Wonder" of all time.
</item 6>

<item 7>
Owasso Independent School District v. Falvo
Owasso Independent School District v. Falvo, 534 U.S. 426 (2002) , was a case in which the United States Supreme Court held in favor of the school district that
students scoring each other's tests and calling out the grades do not violate the Family Educational Rights and Privacy Act of 1974 (FERPA).

 Justice Kennedy wrote the opinion for the unanimous court.

 Justice Scalia wrote a concurring opinion in which he agreed with the ruling, but took issue with parts of Kennedy's opinion.
</item 7>

<item 8>
Buena Vista High School (Michigan)
Buena Vista High School was a public high school located at 3945 East Holland in Buena Vista Charter Township, Michigan and was part of the former Buena Vista
School District.

 The school was closed when the Buena Vista School District was dissolved in July 2013.

 Buena Vista's mascot was the Knights, and its colors were blue and white.

 The school's athletic program competed in the Greater Thumb Conference as a Class C, and later in the Highland Conference as a Class D school.
</item 8>

<item 9>
Lake Worth Community High School
Lake Worth Community High School is a B State of Florida rated public high school located in Lake Worth, Florida.

 Established in 1922 as Lake Worth High School, it is currently one of Palm Beach County's largest schools.

 It has six magnet programs: the award-winning Air Force JROTC led by former Multi-National Award-winning Drill Teams, Tyranny and Fidelis; Medicine and Allied
Health; Child Care and Development; Criminal Justice; Culinary and Drafting and Design.

 The Palm Beach County School Board added the word Community to the names of all public high schools, including Lake Worth High School, in the 1980s.
</item 9>

<item 10>
Burbank School District 111
Burbank School District 111 is an elementary school district located in Burbank, a Chicago suburb just south of Chicago Midway International Airport in Cook
County, Illinois.

 There are seven elementary schools in District 111.

 They are all kindergarten through sixth grade and located within the city of Burbank.

 The elementary schools are: Luther Burbank Elementary School under direction of principal Robert Mocek, principal Marian Stockhausen's Richard Byrd Elementary
School, Jacqueline Kennedy Elementary School under direction of principal Charles Roza, principal Mark Antkiewicz's Rosa Maddock Elementary School, principal
Patricia Donaghue's Frances McCord Elementary School, principal Mary Anne Sheehan's Edward J. Tobin Elementary School, which was reopened in 2007 after being
rebuilt, and principal Mary Rein's Harry Fry Elementary School, which closed after the 2003-2004 school year and reopened during the 2009-2010 school year.

 Graduates from all these elementary schools move on to Liberty Junior High School, which is under direction of principal Jim Martin.

 The district superintendent is Carol Kunst.
</item 10>

<item 11>
Saint Michael the Archangel Church (Monroe, MI)
In 1918 the parish built the present building of St. Michael School which is now a part of Monroe Catholic Elementary Schools.

 The movement to establish the parish started in 1845 by 14 German immigrants who wanted to worship in their native language.

 The only nearby church was St. Mary of the Immaculate Conception right across the river where St. Michael stands today.

 St. Mary's only worshiped in French and wouldn't hold services in other languages like German and Irish.

 The German and Irish families were forced to move to the second floor of the rectory to have mass in their native languages.

 When the German families were able to acquire land they were eager to leave St. Mary's to start a parish of their own.

 They first purchased an empty lot Humphrey Street but the plan was soon abandoned.

 They then purchased the first mayor of Monroe's estate to build the church and it remains the current site of the church.
</item 11>

<item 12>
Mike Hogan (sportscaster)
Mike Hogan (born 1963 in Kingston, Ontario) is a Canadian sportscaster who is a sports talk radio host on TSN Radio 1050 in Toronto.

 He also serves as the play-by-play voice for the Toronto Argonauts of the Canadian Football League for that station's gameday broadcasts.

 Hogan was formerly a long time sports talk radio host on Toronto station CJCL (AM), branded "The Fan 590", until he was relieved of those duties on June 24,
2010.

 On 2017 Oscar Vanity fair party 1st live broadcast Mike Hogan was the podcast hosts.
</item 12>

<item 13>
Riverdale, Georgia
Riverdale is a city in Clayton County, Georgia, United States.

 The population was 15,134 at the 2010 census, up from 12,478 in 2000.

 Riverdale is a suburb just south of Hartsfield–Jackson Atlanta International Airport and is part of the Atlanta metropolitan area.
</item 13>

<item 14>
International Polytechnic High School
International Polytechnic High School, commonly abbreviated merely as iPoly, is a public college preparatory demonstration high school (9-12) located on the
California State Polytechnic University, Pomona (Cal Poly Pomona) campus and operated by the Los Angeles County Office of Education (LACOE) in conjunction with
the College of Education and Integrative Studies at the university.

 iPoly's curriculum is fully accredited by the Western Association of Schools and Colleges and is approved by the University of California and California State
University.

 It maintains a unique affiliation with the Los Angeles County High School for the Arts (LACHSA), which is also run by LACOE.

 Since iPoly does not lie in a fixed school district, it draws students from throughout Los Angeles, San Bernardino, Orange and Riverside counties.

 The majority of students come from the Pomona and San Gabriel valleys.

 In 2009 and 2013, iPoly was honored as a California Distinguished School by the California Department of Education.
</item 14>

<item 15>
Two Rivers High School (Wisconsin)
Two Rivers High School is a high school located in Two Rivers, Wisconsin.

 It was built in 2001 to replace the former Washington High School in downtown Two Rivers.

 The School is located at 4519 Lincoln Avenue Wisconsin Highway 42 on the outskirts of Two Rivers.

 The school athletically takes part in the Eastern Wisconsin Conference.

 Conference rivals include Plymouth High School and Kiel High School.

 A total of 24 Credits and 20 Community Service Hours are required in order to graduate from the school.
</item 15>

<item 16>
Michael Ola
Michael Ola (born April 19, 1988) is an American football offensive tackle for the Buffalo Bills of the National Football League (NFL).

 He played college football at Hampton University and attended Riverdale High School in Riverdale, Georgia.

 He has also been a member of the Jacksonville Sharks, Montreal Alouettes, Miami Dolphins, Chicago Bears, San Diego Chargers, Detroit Lions, Seattle Seahawks
and New York Giants.
</item 16>

<item 17>
North Boone Community Unit School District 200
The current principal is Matt Klett.

 All students who graduate from one of the district elementary schools will consolidate at the fifth grade in one school, called North Boone Upper Elementary
School, whose principal is Mike Greenlee;all students move on to North Boone Middle School, headed by Jeremiah Auble, which educates those in grades seven and
eight.

 The last leg of education this district can provide is to those from grade nine to grade twelve; the facility is called North Boone High School, whose
principal is named Jacob Hubert.

 The current superintendent is Steven Baule.

 The mascot of the district high school is the Viking.
</item 17>

<item 18>
Frank Jackson (Alabama)
Walter Frank Jackson (born March 13, 1915, died 1983), was an Alabama Democratic politician, former business, civic leader, and representative from Opp,
Alabama.

 Jackson served several terms as a member of the Alabama House of Representatives from this area.

 In addition, he served two terms on the Opp City Council from 1952 to 1960; he was a charter member of the Opp Lions Club in 1946, served as president of that
organization from 1945 to 1950, and was still an active member at the time of his death; he was a member of the Opp City Board of Education from 1951 to 1952;
he served two years as president of the Opp Chamber of Commerce from 1950 to 1951 and from 1962 to 1963; he served as Worshipful Master of Opp Lodge number 605
from 1949 to 1951 (Freemasons).
</item 18>

<item 19>
Rich Central High School
Rich Central High School or RCHS is a public four-year high school located in Olympia Fields, Illinois, a southern suburb of Chicago, Illinois, in the United
States.

 The Rich Central Campus serves the cities of Matteson, Richton Park, Country Club Hills, Chicago Heights, Tinley Park, and parts of Olympia Fields.

 It is a part of Rich Township District 227, which also includes Rich East High School and Rich South High School.

 Although the school is located in Olympia Fields, it does not serve the entire village.

 Some Olympia Fields students attend high school at Homewood-Flossmoor High School and Bloom High School, depending on the subdivision where the student
resides.
</item 19>

<item 20>
Dannel McCollum
Dannel McCollum was the mayor of Champaign, Illinois from 1987-1999.

 He is the author of the book "The Lord Was Not on Trial" about his mother Vashti McCollum's landmark 1948 Supreme Court case McCollum v. Board of Education,
which struck down religious education in public schools.

 He also wrote the book "Remembering Champaign County".
</item 20>
=== END ITEM id=b404c29412df7964 ===

=== ITEM id=b9c0e224bd76e5e2 ===
Gold sentences and facts:
Sentence 0: The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the Archdiocese of Birmingham and province of the Catholic Church in Great Britain and is dedicated to Saint Chad of Mercia.
  Fact 0.0: The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the Archdiocese of Birmingham.
  Fact 0.1: The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the province of the Catholic Church in Great Britain.
  Fact 0.2: The Metropolitan Cathedral Church and Basilica of Saint Chad is dedicated to Saint Chad of Mercia.
Sentence 1:  Built by Augustus Welby Pugin and substantially complete by 1841, St Chad's is one of the first four Catholic churches that were constructed after the English Reformation and raised to cathedral status in 1852.
  Fact 1.0: St Chad's was built by Augustus Welby Pugin.
  Fact 1.1: St Chad's was substantially complete by 1841.
  Fact 1.2: St Chad's is one of the first four Catholic churches constructed after the English Reformation.
  Fact 1.3: St Chad's was raised to cathedral status in 1852.
Sentence 2: Chelmsford Cathedral in the city of Chelmsford, Essex, England, is dedicated to St Mary the Virgin, St Peter and St Cedd.
  Fact 2.0: Chelmsford Cathedral is in the city of Chelmsford, Essex, England.
  Fact 2.1: Chelmsford Cathedral is dedicated to St Mary the Virgin.
  Fact 2.2: Chelmsford Cathedral is dedicated to St Peter.
  Fact 2.3: Chelmsford Cathedral is dedicated to St Cedd.
Sentence 3:  It became a cathedral when the Anglican Diocese of Chelmsford was created in 1914 and is the seat of the Bishop of Chelmsford.
  Fact 3.0: Chelmsford Cathedral became a cathedral when the Anglican Diocese of Chelmsford was created in 1914.
  Fact 3.1: Chelmsford Cathedral is the seat of the Bishop of Chelmsford.

Retrieved items:
<item 1>
Chelmsford Cathedral
Chelmsford Cathedral in the city of Chelmsford, Essex, England, is dedicated to St Mary the Virgin, St Peter and St Cedd.

 It became a cathedral when the Anglican Diocese of Chelmsford was created in 1914 and is the seat of the Bishop of Chelmsford.
</item 1>

<item 2>
Ellis Gowing
Gowing was educated at Fort Street High School and the University of Sydney; and ordained in 1907.

 He began his career as a Curate at The Oaks, New South Wales, after which he served at Armidale Cathedral.

 Coming to England he was on the staff of St James the Less, Bethnal Green then domestic chaplain to the Bishop of Chelmsford from 1914 to 1917.

 He was vicar of Prittlewell from 1917 until his death; an honorary canon of Chelmsford Cathedral from 1921 to 1938 and Rural Dean of Canewdon from 1918 to
1938.

 He was given the Freedom of the County Borough of Southend-on-Sea in 1953.
</item 2>

<item 3>
Bishop's House, Birmingham
The Bishop's House in Birmingham, England was designed by Augustus Pugin as the residence of Thomas Walsh, the first Roman Catholic Bishop of Birmingham.

 It was situated opposite St Chad's Cathedral, on the corner of Bath Street and Weaman Street in Birmingham City Centre.
</item 3>

<item 4>
Augustine of Canterbury
Augustine of Canterbury (born first third of the 6th century – died probably 26 May 604) was a Catholic Benedictine monk who became the first Archbishop of
Canterbury in the year 597.

 He is considered the "Apostle to the English" and a founder of the Catholic Church in England.
</item 4>

<item 5>
Dean of Guildford
The Dean of Guildford is the head ("primus inter pares" – first among equals) and chair of the chapter of canons, the ruling body of Guildford Cathedral.

 The dean and chapter are based at the "Cathedral Church of the Holy Spirit" in Guildford.

 The cathedral is the mother church of the Diocese of Guildford and seat of the Bishop of Guildford.

 The current dean is Dianna Gwilliams, who was installed on 15 September 2013.
</item 5>

<item 6>
Brentwood Cathedral
The Cathedral of St Mary and St Helen is the Roman Catholic cathedral in the English town of Brentwood, Essex.

 It is the seat of the Diocese of Brentwood.
</item 6>

<item 7>
Diocese of Salisbury
The Diocese of Salisbury is a Church of England diocese in the south of England, within the ecclesiastical Province of Canterbury.

 The diocese covers most of Dorset (excepting the deaneries of Bournemouth and Christchurch, which fall within the Diocese of Winchester), and most of Wiltshire
(excepting a part in the north and Swindon).

 The diocese is led by the Bishop of Salisbury (Nick Holtam) and the diocesan synod.

 The bishop's seat is at Salisbury Cathedral.
</item 7>

<item 8>
Lichfield Cathedral
Lichfield Cathedral is situated in Lichfield, Staffordshire, England.

 It is the only medieval English cathedral with three spires.

 The Diocese of Lichfield covers all of Staffordshire, much of Shropshire and part of the Black Country and West Midlands.

 The 99th and current Bishop of Lichfield is Michael Ipgrave who was appointed on 10 June 2016.
</item 8>

<item 9>
St Mary de Lode Church, Gloucester
St Mary de Lode Church, Archdeacon Street, Gloucester GL1 2QT, is a Church of England church immediately outside the grounds of Gloucester Cathedral.

 It is believed by some to be on the site of the first Christian church in Britain.

 The church is in the Diocese of Gloucester and Grade I listed by English Heritage.

 It has also been known as "St. Mary Before the Gate of St. Peter", "St. Mary Broad Gate" and "St. Mary De Port".
</item 9>

<item 10>
Dean of Chelmsford
The Dean of Chelmsford is the head ("primus inter pares" – first among equals) and chair of the Cathedral Chapter, the governing body of Chelmsford Cathedral,
the Cathedral Church of St Mary the Virgin, St Peter and St Cedd.

 Before 2000 the post was designated as a provost, which was then the equivalent of a dean at most English cathedrals.

 The cathedral is the mother church of the Diocese of Chelmsford and seat of the Bishop of Chelmsford.

 The Dean of Chelmsford is also responsible for the Chapel of St Peter-on-the-Wall at Bradwell-on-Sea, founded by St Cedd, among the oldest church buildings in
regular use in England.
</item 10>

<item 11>
Minster (church)
Minster is an honorific title given to particular churches in England, most famously York Minster in York, Westminster in London and Southwell Minster in
Southwell.

 The term "minster" is first found in royal foundation charters of the 7th century.

 Although it corresponds to the Latin "monasterium" or monastery, it then designated any settlement of clergy living a communal life and endowed by charter with
the obligation of maintaining the daily office of prayer.

 Widespread in 10th-century Anglo-Saxon England, minsters declined in importance with the systematic introduction of parishes and parish churches from the 11th
century onwards.

 It continued as a title of dignity in later medieval England, for instances where a cathedral, monastery, collegiate church or parish church had originated
with an Anglo-Saxon foundation.

 Eventually a minster came to refer more generally to "any large or important church, especially a collegiate or cathedral church".

 In the 21st century, the Church of England has designated additional minsters by bestowing the status on existing parish churches.
</item 11>

<item 12>
St Paul's Cathedral, Rockhampton
St Paul's Anglican Cathedral is a heritage-listed cathedral at 89 William Street, Rockhampton, Rockhampton Region, Queensland, Australia.

 It was designed principally by Annersley Voysey and built from 1883 to 1953.

 It is also known as St Paul's Church of England and St Paul's Church of England Cathedral.

 It was added to the Queensland Heritage Register on 21 October 1992.

 The associated hall and offices were listed on the Queensland Heritage Register on 23 June 2000.
</item 12>

<item 13>
Guildford Cathedral
The Cathedral Church of the Holy Spirit, Guildford is the Anglican cathedral at Guildford, Surrey, England.

 The Lord Onslow donated the land on which the Cathedral was built with a covenant for this purpose.

 Designed by Sir Edward Maufe and built between 1936 and 1961, it is the seat of the Diocese of Guildford.
</item 13>

<item 14>
St Paul's Cathedral
St Paul's Cathedral, London, is an Anglican cathedral, the seat of the Bishop of London and the mother church of the Diocese of London.

 It sits on Ludgate Hill at the highest point of the City of London and is a Grade 1 listed building.

 Its dedication to Paul the Apostle dates back to the original church on this site, founded in AD 604.

 The present cathedral, dating from the late 17th century, was designed in the English Baroque style by Sir Christopher Wren.

 Its construction, completed in Wren's lifetime, was part of a major rebuilding programme in the City after the Great Fire of London.
</item 14>

<item 15>
Lincoln Cathedral
Lincoln Cathedral or the Cathedral Church of the Blessed Virgin Mary of Lincoln, and sometimes St. Mary's Cathedral in Lincoln, England is the seat of the
Anglican bishop.

 Building commenced in 1088 and continued in several phases throughout the medieval period.

 It was the tallest building in the world for 238 years (1311–1549), and the first building to hold that title after the Great Pyramid of Giza.

 The central spire collapsed in 1549 and was not rebuilt.

 The cathedral is the third largest in Britain (in floor area) after St Paul's and York Minster, being 484 by .

 It is highly regarded by architectural scholars; the eminent Victorian writer John Ruskin declared: "I have always held... that the cathedral of Lincoln is out
and out the most precious piece of architecture in the British Isles and roughly speaking worth any two other cathedrals we have."
</item 15>

<item 16>
York Minster
The Cathedral and Metropolitical Church of Saint Peter in York, commonly known as York Minster, is the cathedral of York, England, and is one of the largest of
its kind in Northern Europe.

 The minster is the seat of the Archbishop of York, the second-highest office of the Church of England, and is the mother church for the Diocese of York and the
Province of York.

 It is run by a dean and chapter, under the Dean of York.

 The title "minster" is attributed to churches established in the Anglo-Saxon period as missionary teaching churches, and serves now as an honorific title.

 Services in the minster are sometimes regarded as on the High Church or Anglo-Catholic end of the Anglican continuum.
</item 16>

<item 17>
St Philip's Cathedral, Birmingham
The Cathedral Church of Saint Philip is the Church of England cathedral and the seat of the Bishop of Birmingham.

 Built as a parish church and consecrated in 1715, St Philip's became the cathedral of the newly formed Diocese of Birmingham in 1905.

 St Philip's was built in the early 18th century in the Baroque style by Thomas Archer and is located on Colmore Row, Birmingham, England.

 The cathedral is a Grade I listed building.

 St Philip's is the third smallest cathedral in England after Derby and Chelmsford.
</item 17>

<item 18>
St Chad's Cathedral, Birmingham
The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the Archdiocese of Birmingham and province of the Catholic Church in Great
Britain and is dedicated to Saint Chad of Mercia.

 Built by Augustus Welby Pugin and substantially complete by 1841, St Chad's is one of the first four Catholic churches that were constructed after the English
Reformation and raised to cathedral status in 1852.

 It is one of only four minor basilicas in England (the others being Downside Abbey, the National Shrine of Our Lady at Walsingham and Corpus Christi Priory,
this last now disused).

 St Chad's is a Grade II* listed building.

 The cathedral is located in a public greenspace near St Chad's Queensway, in central Birmingham.

 s of 2014 the Archbishop was Bernard Longley and the Dean Canon Gerry Breen.
</item 18>

<item 19>
Diocese of Guildford
The Diocese of Guildford is a Church of England diocese covering nine of the eleven districts in Surrey, much of north-east Hampshire and a parish in Greater
London.

 The cathedral is Guildford Cathedral and the bishop is the Bishop of Guildford.

 Of the two provinces of the church it falls within the Province of Canterbury.
</item 19>

<item 20>
St Chad's College, Durham
St Chad's College is a recognised (independent) college of Durham University in England, founded in 1904 as an Anglican hall for the training of Church of
England clergy.

 The main part of the college is located on the Bailey, occupying nine historic buildings at the east end of Durham Cathedral.

 It neighbours Hatfield College to its north, while St John's College and St Cuthbert's Society are to its south.

 The college is named after St Chad of Mercia, a 7th-century bishop.
</item 20>
=== END ITEM id=b9c0e224bd76e5e2 ===

=== ITEM id=811f51e037ef3fd1 ===
Gold sentences and facts:
Sentence 0: The new season of The Little Couple premiered on September 19 , 2017 .
  Fact 0.0: A new season of The Little Couple premiered on September 19, 2017.

Retrieved items:
<item 1>
The Little Couple
22 73 `` The Start of Something Big '' October 25 , 2011 ( 2011 - 10 - 25 ) 1.12 Bill and Jen ' must decide if they are willing to have their two embryos go
through genetic testing . 23 74 `` A Little More Q & A '' October 25 , 2011 ( 2011 - 10 - 25 ) 1.14 Bill and Jen take viewer questions and an inside view of the
past four seasons . 24 75 `` Are We Pregnant ? '' November 1 , 2011 ( 2011 - 11 - 01 ) 1.50 Bill and Jen 's embryos have thawed and now it 's time to transfer
them to their surrogate . Season 5 ( 2012 -- 13 ) ( edit ) No. in series No. in season Title Original air date U.S. viewers ( millions ) 76 `` Getting Back on
Track '' March 20 , 2012 ( 2012 - 03 - 20 ) 1.11 Bill and Jen are ready to move forward following their surrogate 's miscarriage .
</item 1>

<item 2>
The Little Couple
9 135 `` New Challenges '' March 1 , 2016 ( 2016 - 03 - 01 ) N / A Jen and Bill have a night out just for adults at a local escape room . Meanwhile , Zoey has
her first Indian dance lesson ; and the family attends a Chinese lantern festival in Houston . 10 136 `` A Little 4 - 1 - 1 '' March 8 , 2016 ( 2016 - 03 - 08 )
N / A Bill and Jen answer questions and go over topics like parenting , issues from being little people , and having their own television show . References (
edit ) Jump up ^ `` TLC Heats Up Summer Schedule with New Premieres '' . The Futon Critic. April 27 , 2009 . Retrieved April 19 , 2013 . Jump up ^ Srikameswaran
, Anita ( August 7 , 2001 ) . `` Meet Dr. Arnold '' . Post-Gazette . Retrieved August 6 , 2013 . Jump up ^ George , Cindy ( May 24 , 2009 ) .
</item 2>

<item 3>
The Little Couple
`` ' The Little Couple ' Season 6 to Premiere Tuesday , March 4 on TLC '' . TV by the Numbers ( Press release ) . Retrieved February 5 , 2014 . Jump up ^ ``
Tuesday 's Cable Ratings : 10 - 19 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 10 - 26 - 10 '' . The Futon Critic . Jump up ^ ``
Tuesday 's Cable Ratings : 11 - 2 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 11 - 9 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday
's Cable Ratings : 11 - 23 - 10 '' . The Futon Critic . Jump up ^ `` Tuesday 's Cable Ratings : 11 - 30 - 10 '' . The Futon Critic . ^ Jump up to : `` Tuesday
's Cable Ratings : 5 - 31 - 11 '' . The Futon Critic .
</item 3>

<item 4>
The Little Couple
18 50 `` Pushing the House Forward '' November 30 , 2010 ( 2010 - 11 - 30 ) 1.59 Jen is needed on a case at the hospital leaving Bill to communicate her visions
for the look of the house . 19 51 `` This Changes Everything '' December 7 , 2010 ( 2010 - 12 - 07 ) N / A A big week for the couple ; Bill 's parents are in
town , and a big conversation with Dr. Boostanfar is on the horizon . The couple learn that Jen 's hormone shots are not doing as well as they first expected .
Season 4 ( 2011 ) ( edit ) No. in series No. in season Title Original air date U.S. viewers ( millions ) 52 `` Third Time 's a Charm ? '' May 31 , 2011 ( 2011 -
05 - 31 ) 1.19 The discovery of two fertile eggs leave Bill and Jen to wonder if there will be a reason to celebrate .
</item 4>

<item 5>
The Little Couple
10 42 `` New House , New Hormones ! '' October 12 , 2010 ( 2010 - 10 - 12 ) N / A Jen and Bill check up on the construction of their new home . And later on ,
it 's time for Jen 's first fertility medication . 11 43 `` Cruisin ' to the Caribbean '' October 12 , 2010 ( 2010 - 10 - 12 ) N / A Bill , Jen , and the entire
family are invited by Bill 's brother to go on a cruise to the Bahamas . 12 44 `` We Have a Project '' October 19 , 2010 ( 2010 - 10 - 19 ) 1.14 Jen 's parents
consider moving to Houston with the prospect of Jen and Bill giving them a grandchild . 13 45 `` Rocky 's Companion '' October 26 , 2010 ( 2010 - 10 - 26 ) 1.15
Jen 's hip pain keeps her from helping on chore day . Also , Bill steps up while Jen scopes out dog adoption sites online . 14 46 `` What 's Up Doctors ? ''
</item 5>

<item 6>
The Little Couple
The Little Couple - wikipedia The Little Couple Jump to : navigation , search The Little Couple Genre Reality Starring Bill Klein Jennifer Arnold - Klein
William Rijin Klein Zoey Nidhi Klein Country of origin United States Original language ( s ) English No. of seasons 8 No. of episodes 134 Production Executive
producer ( s ) Eric Schotz Ruth Rivin Melissa Tallerine Producer ( s ) Elizabeth Massie Oliver Oertel Sonya Gay Bourn Editor ( s ) Adrian Herrera Paul Yates
Ryan Ely Scott Reynolds Camera setup Multiple Running time 22 to 24 minutes Production company ( s ) LMNO Productions Release Original network TLC Picture
format 480i ( SDTV ) 1080i ( HDTV ) Original release May 26 , 2009 ( 2009 - 05 - 26 ) -- present External links Website www.thelittlecouple.net The Little
Couple is an American reality television series on TLC that debuted May 26 , 2009 . The series features Bill Klein , a businessman , and Dr. Jennifer Arnold , a
neonatologist , who both have skeletal dysplasia .
</item 6>

<item 7>
The Little Couple
in season No. in series Title Original air date U.S. viewers ( millions ) 111 `` Zoey Makes 4 '' March 4 , 2014 ( 2014 - 03 - 04 ) 3.89 Jen and Bill go on a
trip to India to pick up their adopted daughter , Zoey , but they wonder how Will will react upon meeting his new baby sister . 112 `` The Unexpected '' March
11 , 2014 ( 2014 - 03 - 11 ) 3.16 Jen begins to feel ill on the way to New Delhi while she and Bill are in India to pick up their daughter , Zoey . She must
make a difficult decision in which she has to leave New Delhi and return to the U.S , affecting the whole family . 113 `` We 're in This Together '' March 18 ,
2014 ( 2014 - 03 - 18 ) 3.21 Jen finds out she has cancer and must go through treatment . Afterwards , the family decorates for Christmas .
</item 7>

<item 8>
The Little Couple
Arnold 's mother Judy manages the store . Season 5 began on March 20 , 2012 , and follows Klein and Arnold as they move into their custom - built dream home and
launch a brand - new business . In March 2013 , they adopted their son , Will , from Hohhot , China . The adoption of their son , who also has dwarfism , is
featured in Season 5 . On October 15 , 2013 , they adopted a daughter , Zoey , also a little person , from Delhi , India . The series went into an hiatus on
June 4 , 2013 , and returned on August 13 , 2013 . In December 2013 , Arnold revealed that she was diagnosed with a rare form of cancer , stage 4
choriocarcinoma , due to a non-viable pregnancy she had suffered in September 2013 . She allowed the cameras to document her struggle . Season 6 premiered on
March 4 , 2014 . It features Zoey 's adoption , Arnold 's cancer treatment , Will 's fourth birthday , baptisms , the holiday season , and Arnold 's 40th
birthday .
</item 8>

<item 9>
The Little Couple
The new season of The Little Couple premiered on September 19 , 2017 . Television appearances ( edit ) The Oprah Winfrey Show ( March 9 , 2009 ) The Today Show
( July 7 , 2009 ) The Dr. Oz Show ( October 1 , 2009 ) Good Day L.A. ( December 16 , 2009 ) The Wendy Williams Show ( May 25 , 2010 ) ABC News ( May 25 , 2010 )
KHOU Great Day Houston ( August 19 , 2010 ) The Doctors ( 2008 TV series ) ( October 6 , 2010 ) ABC 13 ( November 18 , 2010 ) Good Day L.A. ( August 2 , 2011 )
KHOU : Great Day Houston ( August 2 , 2011 ) Extreme Makeover : Home Edition ( October 16 , 2011 ) KHOU : Great Day Houston ( November 23 , 2011 ) KHOU : Great
Day Houston ( February 2 , 2012 ) Fox News ( March 19 , 2012 ) Anderson ( March 20 ,
</item 9>

<item 10>
The Little Couple
12 138 `` A Little Q&A '' June 30 , 2015 ( 2015 - 06 - 30 ) 1.44 Jen and Bill answer questions from their fans about their lives and feelings . Season 8 ( 2016
) ( edit ) No. in season No. in series Title Original air date U.S. viewers ( million ) 127 `` Zoey 's 4th Birthday '' January 5 , 2016 ( 2016 - 01 - 05 ) 2.61
In the Season 10 premiere , Zoey 's about to turn 4 , and Jen decides on a princess tea party theme for her celebration , but Bill worries that her planning is
a bit over the top . 128 `` Back to School '' January 12 , 2016 ( 2016 - 01 - 12 ) 2.09 The kids get haircuts as the new school year approaches . Also : Bill
takes Will grocery shopping for his lunches ; and Jen and Zoey go for a mani - pedi . 129 `` Safety First ! ''
</item 10>

<item 11>
The Little Couple
129 `` Safety First ! '' January 19 , 2016 ( 2016 - 01 - 19 ) N / A A visit to a fire station gives Will the thrill of meeting firefighters and riding in a fire
truck . Meanwhile , Will and Zoey take a swimming lesson . 130 `` A Fashion Show '' January 26 , 2016 ( 2016 - 01 - 26 ) N / A A fashion show for dogs is an
ambitious undertaking for Bill 's pet store , but he worries that the attendance could be sparse . Also : The family visit the Children 's Museum of Houston . 5
131 `` Big Family Changes '' February 2 , 2016 ( 2016 - 02 - 02 ) N / A Jen 's parents are moving to Florida , the family helps with their garage sale , where
Will and Zoey provide cold beverages with a lemonade stand .
</item 11>

<item 12>
The Little Couple
Arnold is a neonatologist who works at the Texas Children 's Hospital , and Klein is a medical supplies and telemarketing businessman . They were originally
introduced in a one - hour TLC special , Little People : Just Married . Season 1 of the show premiered on May 26 , 2009 . Season 2 premiered on October 27 ,
2009 . On February 22 , 2010 , TLC renewed The Little Couple for a third season consisting of 20 episodes . The mid-season finale aired after 9 episodes on July
27 , 2010 , and season 3 returned on October 12 , 2010 . It was announced on Facebook that the show would be returning for its 4th season on May 31 , 2011 .
Again , the season was split , with the second half of season 4 premiering on September 27 , 2011 . In February 2012 , Klein opened Rocky&Maggie in Rice Village
Houston . named after their pets Chihuahua Rocky and rescue mutt terrier Maggie . Arnold 's mother Judy manages the store .
</item 12>

<item 13>
The Little Couple
6 81 `` A Store is Born '' April 3 , 2012 ( 2012 - 04 - 03 ) 0.82 Bill needs to renovate his new pet store and hire employees . Judy helps Bill interview
potential employees and Jen gives her opinion on the design . 7 82 `` A Very Klein Christmas '' April 10 , 2012 ( 2012 - 04 - 10 ) 0.87 Bill and Jen are having
a big holiday celebration with both their families in their new house . 8 83 `` Ready , Set , Relax ! '' April 10 , 2012 ( 2012 - 04 - 10 ) 0.84 Between their
recent surrogacy attempt and the busy holidays , life has become very stressful for Bill and Jen . Bill takes Jen to Galveston for a surprise weekend at the
beach . 9 84 `` Grand Opening Weekend '' April 17 , 2012 ( 2012 - 04 - 17 ) 0.68 It 's Grand Opening Weekend for Bill 's new pet store . Jen finds out she needs
to get to Los Angeles for an egg extraction during the celebration .
</item 13>

<item 14>
The Little Couple
The interior designer shows them his design plans for the new house . 18 69 `` There 's No Place Called Home '' October 11 , 2011 ( 2011 - 10 - 11 ) 1.14 Bill
and Jen are desperately trying to find a suitable temporary living situation while their custom home nears completion . Dave and Judy , Jen 's parents , are
arriving from Florida . 19 70 `` You Bowl Me Over '' October 11 , 2011 ( 2011 - 10 - 11 ) 1.21 Jen , Bill , Judy , Dave and their five dogs are still living in
a rental apartment . To blow off steam , the family goes bowling . 20 71 `` Home at Last '' October 18 , 2011 ( 2011 - 10 - 18 ) 1.15 The Little Couple is just
days away from owning a custom - built dream home . 21 72 `` It 's All by Design ! '' October 18 , 2011 ( 2011 - 10 - 18 ) 1.25 The Little Couple is on the
verge of moving into their new home and getting pregnant at the same time .
</item 14>

<item 15>
The Little Couple
2012 ) Anderson ( March 20 , 2012 ) Episodes ( edit ) Season Episodes Originally aired First aired Last aired 14 May 26 , 2009 August 4 , 2009 18 October 27 ,
2009 February 23 , 2010 19 June 1 , 2010 December 7 , 2010 24 May 31 , 2011 November 1 , 2011 5 35 March 20 , 2012 October 15 , 2013 6 16 March 4 , 2014 June 17
, 2014 7 12 December 2 , 2014 June 30 , 2015 8 10 January 5 , 2016 March 8 , 2016 Season 1 ( 2009 ) ( edit ) No. in series No. in season Title Original air date
0 0 `` Little People : Just Married '' January 19 , 2009 ( 2009 - 01 - 19 ) Bill Klein and Jennifer Arnold are introduced in this one - hour special following
them before , during , and after their wedding .
</item 15>

<item 16>
The Little Couple
14 65 `` Will You Be My Surrogate ? '' September 27 , 2011 ( 2011 - 09 - 27 ) 1.31 The Little Couple meet Cindy and James , the couple that may be their
surrogate family . 15 66 `` See You Later , Alligator ? '' September 27 , 2011 ( 2011 - 09 - 27 ) 1.01 While Bill goes camping , Jen works with a local interior
designer . 16 67 `` Uncle Bill '' October 4 , 2011 ( 2011 - 10 - 04 ) 1.09 The couple heads to Florida to meet the newest member of the Klein family . The baby
reinforces Bill and Jen 's desire that they are ready to become parents . 17 68 `` Mother Knows Best '' October 4 , 2011 ( 2011 - 10 - 04 ) 1.04 Jen 's mom is
in town to help the couple pack up their rental house . The interior designer shows them his design plans for the new house .
</item 16>

<item 17>
The Little Couple
15 '' . Showbuzz Daily . The Little Couple Starring Bill Klein Jennifer Arnold Episodes Little Couple : Just Married TLC original programming 7 Little Johnstons
10 Years Younger 48 Hours 90 Day Fiancé All About Sex Breaking Amish Buying Naked Cake Boss Curvy Brides Extreme Cheapskates Four Weddings Gypsy Sisters A
Haunting Home Sweet Bus I Am Jazz I Found The Gown Leah Remini : It 's All Relative The Little Couple Little People , Big World Long Island Medium Long Lost
Family Love , Lust or Run My 600 - lb Life My Big Fat Fabulous Life My Big Fat Gypsy Wedding My Big Fat American Gypsy Wedding My Giant Life My Strange
Addiction Next Great Baker Kate Plus 8 Kindred Spirits OutDaughtered Outrageous 911 Our Little Family Paranormal Lockdown Randy to the Rescue Say Yes to the
Dress Say Yes to the Dress : Atlanta Say Yes to the Dress : Bridesmaids Say Yes to the Dress : Randy Knows Best Say Yes to the Dress : The Big Day Secretly
Pregnant Sex Sent Me to the ER Something Borrowed , Something New The Willis Family Too Close to Home Untold Stories of the E.R.
</item 17>

<item 18>
The Little Couple
The couple has tests to determine if they can have a baby . 35 `` There 's an Art to It '' June 15 , 2010 ( 2010 - 06 - 15 ) N / A The couple celebrates their
second wedding anniversary . In honor of being together for two years , Bill gives Jen two of everything , including flowers and cards . 36 `` Runway Dreams ''
June 22 , 2010 ( 2010 - 06 - 22 ) N / A The couple goes to their first fashion show , which features spring dresses celebrity designer , Chloe Dao . Chloe also
surprises Jen by showing how she will make a dress for her . 5 37 `` Spotlight on Jen '' June 29 , 2010 ( 2010 - 06 - 29 ) N / A Jen is asked to speak at a
pediatric conference in Atlanta . Jen gets to show off her custom - made gown at the gala reception . 6 38 `` It 's Comedy Tonight ! ''
</item 18>

<item 19>
The Little Couple
Jump up ^ George , Cindy ( May 24 , 2009 ) . `` Houston doc 's tale to be featured in TV 's Little Couple '' . The Houston Chronicle . Retrieved August 6 , 2013
. Jump up ^ O'Hare , Kate ( June 18 , 2009 ) . `` ' The Little Couple ' takes on the world '' . The Sudbury Star . Retrieved August 6 , 2013 . Jump up ^ Gorman
, Bill ( February 22 , 2010 ) . `` The Little Couple Renewed For Third Season By TLC '' . TV by the Numbers .
</item 19>

<item 20>
The Little Couple
15 125 `` Jen 's Big 4 - 0 '' June 10 , 2014 ( 2014 - 06 - 10 ) 2.90 Jen gets ready to turn 40 and thinks the family are going to the beach in Galveston , Texas
, but Bill has a surprise in store for her milestone birthday . 16 126 `` I Do ... Again '' June 17 , 2014 ( 2014 - 06 - 17 ) 3.06 Bill reveals the vow renewal
he has been planning and high winds put the ceremony in jeopardy . Season 7 ( 2014 -- 15 ) ( edit ) No. in season No. in series Title Original air date U.S.
viewers ( million ) 127 `` Have a Little Faith '' December 2 , 2014 ( 2014 - 12 - 02 ) 2.61 Will and Zoey are baptized in Florida . Later , the family takes a
trip to Washington , D.C.
</item 20>
=== END ITEM id=811f51e037ef3fd1 ===

=== ITEM id=9936abb89215b24c ===
Gold sentences and facts:
Sentence 0:  The Gaels, led by sixth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic Conference (MAAC).
  Fact 0.0: The Gaels were led by sixth year head coach Tim Cluess.
  Fact 0.1: The Gaels played their home games at the Hynes Athletic Center.
  Fact 0.2: The Gaels were members of the Metro Atlantic Athletic Conference (MAAC).
Sentence 1:  The Cyclones were coached by Steve Prohm, who was in his 1st season.
  Fact 1.0: The Cyclones were coached by Steve Prohm.
  Fact 1.1: Steve Prohm was in his 1st season.

Retrieved items:
<item 1>
Johnny Majors
John Terrill Majors (born May 21, 1935) is a former American football player and coach.

 A standout halfback at the University of Tennessee, he was an All-American in 1956 and a two-time winner of the Southeastern Conference Most Valuable Player
award, in 1955 and 1956.

 He finished second to Paul Hornung in voting for the Heisman Trophy in 1956.

 Majors served as the head football coach at Iowa State University (1968–1972), the University of Pittsburgh (1973–1976, 1993–1996), and Tennessee (1977–1992),
compiling a career college football record of 185–137–10.

 His 1976 Pittsburgh squad won a national championship after capping a 12–0 season with a victory in the Sugar Bowl.

 Majors was inducted into the College Football Hall of Fame as a player in 1987.
</item 1>

<item 2>
David Hobbs (basketball)
David A. Hobbs (born April 25, 1949) is an American basketball coach.

 Hobbs currently serves as a special assistant to Iowa State's head coach Steve Prohm.

 He was the men's head coach at the University of Alabama from 1992 to 1998 and also was an assistant coach at Alabama, the University of Kentucky and Virginia
Commonwealth University.
</item 2>

<item 3>
2012–13 Murray State Racers men's basketball team
The 2012–13 Murray State Racers men's basketball team represented Murray State University during the 2012–13 NCAA Division I men's basketball season.

 The Racers, led by second year head coach Steve Prohm, played their home games at the CFSB Center and were members of the West Division of the Ohio Valley
Conference.

 They finished the season 21–10, 10–6 in OVC play to be champions of the West Division.

 They advanced to the championship game of the OVC Tournament where they lost to Belmont in overtime.

 Despite the 21 wins, they did not participate in a post season tournament.
</item 3>

<item 4>
2012–13 Iona Gaels men's basketball team
The 2012–13 Iona Gaels men's basketball team represented Iona College during the 2012–13 NCAA Division I men's basketball season.

 The Gaels, led by third year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference.

 They finished the season 20–14, 11–7 in MAAC play to finish in a tie for fourth place.

 They were champions of the MAAC Tournament, defeating Manhattan in the championship game, to earn an automatic bid to the 2013 NCAA Tournament where they lost
in the second round to Ohio State.
</item 4>

<item 5>
2013–14 Iona Gaels men's basketball team
The 2013–14 Iona Gaels men's basketball team represented Iona College during the 2013–14 NCAA Division I men's basketball season.

 The Gaels, led by fourth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference.

 They finished the season 22–11, 17–3 to win the MAAC regular season championship.

 They advanced to the championship game of the MAAC Tournament where they lost to Manhattan.

 As a regular season conference champion who failed to win their conference tournament, they received an automatic bid to the National Invitation Tournament
where they lost in the first round to Louisiana Tech.
</item 5>

<item 6>
2016–17 Iona Gaels men's basketball team
The 2016–17 Iona Gaels men's basketball team represented Iona College during the 2016–17 NCAA Division I men's basketball season.

 The Gaels, led by seventh year head coach Tim Cluess, played their home games at the Hynes Athletic Center in New Rochelle, New York as members of the Metro
Atlantic Athletic Conference (MAAC).

 They finished the season 22–13, 12–8 in MAAC play to finish in a tie for third place.

 They defeated Rider, Saint Peter's and Siena to be champions of the MAAC Tournament.

 They received the MAAC's automatic bid to the NCAA Tournament where they lost in the First Round to Oregon.
</item 6>

<item 7>
Tim Bedore
Tim Bedore (born c. 1957) is an American comedian born in Chicago, IL.

 His parents moved to Stevens Point, Wisconsin when he was a child.

 He attended Pacelli High School (Wisconsin) in Stevens Point and the Appleton High School-West, where he graduated.
</item 7>

<item 8>
Dan Hurley
Daniel S. Hurley (born January 16, 1973) is currently the head basketball coach at the University of Rhode Island.

 He was named head coach on March 20, 2012 after a two-year stint at Wagner College.

 Prior to Wagner, Hurley had a standout career as head coach of Saint Benedict's Preparatory School, where he built the New Jersey school into one of the top
high school basketball programs in America.

 Dan Hurley is the son of Hall of Fame high school coach Bob Hurley and younger brother of former Duke and Sacramento Kings guard Bobby Hurley.
</item 8>

<item 9>
2015–16 Iowa State Cyclones men's basketball team
The 2015–16 Iowa State Cyclones men's basketball team represents Iowa State University during the 2015–16 NCAA Division I men's basketball season.

 The Cyclones were coached by Steve Prohm, who was in his 1st season.

 They played their home games at Hilton Coliseum in Ames, Iowa and competed in the Big 12 Conference.
</item 9>

<item 10>
Bob Hurley
Robert Emmet Hurley, Sr. (born July 31, 1947) is a basketball coach at St. Anthony High School in Jersey City, New Jersey.

 Hurley has amassed 28 state championships and more than 1000 wins in 39 years as a coach.

 On February 2, 2011, Hurley became the tenth coach in high school history to win 1000 games.

 He is featured in the documentary "The Street Stops Here".

 Five of his teams have gone undefeated.

 On April 5, 2010, he was announced as the only coach to be inducted into the Naismith Memorial Basketball Hall of Fame that year and only the third high school
coach in history to be so honored; he was formally inducted on August 13 of that year.

 Hurley is the father of Bobby Hurley, a former All-American point guard at Duke and the head basketball coach at Arizona State, and Dan Hurley, who was hired
in February 2012 to coach the University of Rhode Island after two years of coaching at Wagner College and nine years coaching at Newark's Saint Benedict's
Preparatory School, also one of the top high school programs in the nation.
</item 10>

<item 11>
2015–16 Iona Gaels men's basketball team
The 2015–16 Iona Gaels men's basketball team represented Iona College during the 2015–16 NCAA Division I men's basketball season.

 The Gaels, led by sixth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference (MAAC).

 They finished the season 22–11, 16–4 in MAAC play to finish in second place.

 They defeated Canisius, Siena, and Monmouth to be champions of the MAAC Tournament and earn the conference's automatic bid to the NCAA Tournament where, as a
#13 seed, they lost in the first round to Iowa State.
</item 11>

<item 12>
Bobby Hurley
Robert Matthew Hurley (born June 28, 1971) is an American basketball coach, and former college and professional player.

 Hurley is currently the head coach of the Arizona State men's team.

 He was previously the head coach at Buffalo.

 Before becoming a head coach he was an assistant coach for Wagner and an associate head coach for Rhode Island on the staffs of his younger brother Dan.
</item 12>

<item 13>
2014–15 Iona Gaels men's basketball team
The 2014–15 Iona Gaels men's basketball team represented Iona College during the 2014–15 NCAA Division I men's basketball season.

 The Gaels, led by fifth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference.

 They finished the season 26–9, 17–3 in MAAC play to finish win the MAAC regular season championship.

 They defeated Siena and Monmouth to advance to the championship game of the MAAC Tournament where they lost to Manhattan.

 As a regular season champion who failed to win their conference tournament, they received an automatic bid to the National Invitation Tournament where they
lost in the first round to Rhode Island.
</item 13>

<item 14>
Rudy Lavik
Rudolph H. "Rudy" Lavik (April 30, 1892 – September 29, 1979) was an American football and basketball coach and college athletics administrator.

 He served as the head football coach at Concordia College in Moorhead, Minnesota from 1920 to 1921, at Arizona State Teacher's College of Flagstaff—now
Northern Arizona University—from 1928 to 1932, and at Arizona State Teachers College at Tempe—now Arizona State University—from 1933 to 1937, compiling a career
college football record of 37–42–7.

 Lavik was also the head basketball coach at Arizona State Flagstaff (1927–1931) and Arizona State Tempe (1933–1935, 1939–1948), tallying a career college
basketball mark of 146–137.

 In addition he served as the athletic director at Arizona State from 1933 to 1949.

 He was a graduate of Springfield College in Springfield, Massachusetts.
</item 14>

<item 15>
Sylvester Croom
Sylvester Croom Jr. (born September 25, 1954) is an American football coach.

 He is currently the running backs coach for the NFL's Tennessee Titans.

 He was the head coach at Mississippi State University from 2004 to 2008, and the first African American head football coach in the Southeastern Conference.

 His father, Sylvester Croom, Sr., was himself an All-American football player at Alabama A&M, later the team chaplain at the University of Alabama, and has
been recognized by that school as one of the state's 40 pioneers of civil rights.

 Since his time at Mississippi State, Croom, Jr. has served as running backs coach for three teams in the National Football League.
</item 15>

<item 16>
2010–11 Iona Gaels men's basketball team
The 2010–11 Iona Gaels men's basketball team represented Iona College during the 2010–11 NCAA Division I men's basketball season.

 The Gaels, led by first year head coach Tim Cluess, played their home games at Hynes Athletics Center and are members of the Metro Atlantic Athletic
Conference.

 They finished the season 25–12, 13–5 in MAAC and lost in the championship game of the 2011 MAAC Men's Basketball Tournament to Saint Peter's.

 They were invited to the 2011 CollegeInsider.com Tournament where they advanced to the championship game before falling to Santa Clara.
</item 16>

<item 17>
2011–12 Iona Gaels men's basketball team
The 2011–12 Iona Gaels men's basketball team represented Iona College during the 2011–12 NCAA Division I men's basketball season.

 The Gaels, led by second year head coach Tim Cluess, played their home games at the Hynes Athletic Center and are members of the Metro Atlantic Athletic
Conference.

 The Gaals were MAAC regular season champions but failed to win the MAAC Basketball Tournament after losing to Fairfield in the semifinals.

 They received an at–large bid to the 2012 NCAA Tournament where they lost to BYU in the "First Four" round.

 The Gaels led BYU by 25 points in the 2nd half.

 It was the largest comeback in NCAA Tournament history.
</item 17>

<item 18>
2012–13 Wagner Seahawks men's basketball team
The 2012–13 Wagner Seahawks men's basketball team represented Wagner College during the 2012–13 NCAA Division I men's basketball season.

 The Seahawks were led by the youngest men's head coach in NCAA Division I, Bashir Mason, who was 28 when he was elevated from an assistant position in March
2012 following the departure of Dan Hurley for Rhode Island.

 The Seahawks played their home games at Spiro Sports Center and were members of the Northeast Conference.

 They finished the season 19–12, 12–6 in NEC play to finish in a three way tie for second place.

 They advanced to the semifinals of the Northeast Tournament where they lost to Long Island.

 For the second consecutive year, despite a winning record, Wagner choose not to participate in a post season tournament.
</item 18>

<item 19>
Tim Esmay
Tim Esmay is an American baseball coach.

 He is the former head coach of the Arizona State Sun Devils baseball team.

 He was the head coach of the Arizona State Sun Devils baseball team from prior to the 2010 season until the end of the 2014 season, when he announced his
resignation.

 Esmay is an Arizona State alumnus, and he played baseball there from 1986–1987.

 After graduating from Arizona State in 1987, Esmay served as an assistant at Arizona State, Grand Canyon, and Utah.

 He was Utah's head coach from 1997–2004, before he was hired as an assistant at Arizona State prior to the 2005 season.
</item 19>

<item 20>
Nate Oats
Nathanael "Nate" Oats (born October 13, 1974) is an American basketball coach.

 He is currently the head basketball coach at the State University of New York at Buffalo, following two seasons as an assistant coach under Bobby Hurley.

 Oats was named head coach on April 11, 2015 after Hurley was hired by Arizona State as head coach.

 In only his first season as head coach, he took the Buffalo Bulls to their second straight NCAA Tournament bid after winning the Mid-American Conference
Championship.
</item 20>
=== END ITEM id=9936abb89215b24c ===
