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

=== ITEM id=8f3bd9fc8d2a4f0e ===
Gold sentences and facts:
Sentence 0: A vanishing point is a point on the image plane of a perspective drawing where the two - dimensional perspective projections ( or drawings ) of mutually parallel lines in three - dimensional space appear to converge . When the set of parallel lines is perpendicular to a picture plane , the construction is known as one - point perspective , and their vanishing point corresponds to the oculus , or `` eye point '' , from which the image should be viewed for correct perspective geometry . Traditional linear drawings use objects with one to three sets of parallels , defining one to three vanishing points .
  Fact 0.0: A vanishing point is a point on the image plane of a perspective drawing.
  Fact 0.1: In a perspective drawing, the two-dimensional perspective projections, or drawings, of mutually parallel lines in three-dimensional space appear to converge at a vanishing point.
  Fact 0.2: When the set of parallel lines is perpendicular to a picture plane, the construction is known as one-point perspective.
  Fact 0.3: In one-point perspective, the vanishing point corresponds to the oculus, or "eye point", from which the image should be viewed for correct perspective geometry.
  Fact 0.4: Traditional linear drawings use objects with one to three sets of parallels.
  Fact 0.5: Traditional linear drawings define one to three vanishing points.

Retrieved items:
<item 1>
Vanishing point
A line segment on the image corresponds to a great circle on this sphere , and the vanishing point in the image is mapped to a point . The Gaussian sphere has
accumulator cells that increase when a great circle passes through them , i.e. in the image a line segment intersects the vanishing point . Several
modifications have been made since , but one of the most efficient techniques was using the Hough Transform , mapping the parameters of the line segment to the
bounded space . Cascaded Hough Transforms have been applied for multiple vanishing points . The process of mapping from the image to the bounded spaces causes
the loss of the actual distances between line segments and points . In the search step , the accumulator cell with the maximum number of line segments passing
through it is found . This is followed by removal of those line segments , and the search step is repeated until this count goes below a certain threshold . As
more computing power is now available , points corresponding to two or three mutually orthogonal directions can be found . Applications of vanishing points (
edit ) Use of cross-ratios in projective geometry to measure real - world dimensions of features depicted in a perspective projection .
</item 1>

<item 2>
Vanishing point
She notes , in terms of projective geometry , the vanishing point is the image of the point at infinity associated with L , as the sightline from O through the
vanishing point is parallel to L . Vanishing line ( edit ) As a vanishing point originates in a line , so a vanishing line originates in a plane α that is not
parallel to the picture π . Given the eye point O , and β the plane parallel to α and lying on O , then the vanishing line of α is β ∩ π . For example , when α
is the ground plane and β is the horizon plane , then the vanishing line of α is the horizon line β ∩ π . Anderson notes , `` Only one particular vanishing line
occurs , often referred to as the `` horizon '' . To put it simply , the vanishing line of some plane , say α , is obtained by the intersection of the image
plane with another plane , say β , parallel to the plane of interest ( α ) , passing through the camera center . For different sets of lines parallel to this
plane α , their respective vanishing points will lie on this vanishing line .
</item 2>

<item 3>
Objects in mirror are closer than they appear
Iranian film Objects in Mirror ( fa ) See also ( edit ) Blind spot ( automobile ) Blind spot monitor Driver visibility Parking sensors Rear - view mirror Mind
the gap , another safety warning used at various London Underground stations that has also become a well - known catchphrase . References ( edit ) Jump up ^ For
example , in the U.S , PART 571 Federal Motor Vehicle Safety Standards , Section 571.111 S5. 4.2 `` Each convex mirror shall have permanently and indelibly
marked at the lower edge of the mirror 's reflective surface , in letters not less than 4.8 mm nor more than 6.4 mm high the words `` Objects in Mirror Are
Closer Than They Appear . '' Jump up ^ Why does the passenger side window on my car state ' objects in mirror are closer than they appear ? ' Explanation from
PhysLink.com .
</item 3>

<item 4>
Vanishing point
This is one - point perspective . Similarly , when the image plane intersects two world - coordinate axes , lines parallel to those planes will meet at infinity
and form two vanishing points . This is called two - point perspective . In three - point perspective the image plane intersects the x , y , and z axes and
therefore lines parallel to these axes intersect , resulting in three different vanishing points . See also : Property 1 below Theorem ( edit ) The vanishing
point theorem is the principal theorem in the science of perspective . It says that the image in a picture plane π of a line L in space , not parallel to the
picture , is determined by its intersection with π and its vanishing point . Some authors have used the phrase , `` the image of a line includes its vanishing
point '' . Guidobaldo del Monte gave several verifications , and Humphry Ditton called the result the `` main and Great Proposition '' . Brook Taylor wrote the
first book in English on perspective in 1714 , which introduced the term `` vanishing point '' and was the first to fully explain the geometry of multipoint
perspective , and historian Kirsti Andersen compiled these observations .
</item 4>

<item 5>
The warning “Objects in mirror are closer than they appear” is required on passenger-side mirrors in the United States, Canada, Nepal, India, and Saudi Arabia.
These mirrors are convex, providing a wider field of view but making objects look smaller and farther away than they are. The warning reminds drivers to account
for this distortion before maneuvers such as changing lanes.
</item 5>

<item 6>
Vanishing point
If we know the coordinates of one of these points , say v , and the direction of a straight line on the image plane , which passes through a second point , say
v , we can compute the coordinates of both v and v 3 . Let A , B , and C be three mutually orthogonal straight lines in space and v ≡ ( x , y , f ) , v ≡ ( x ,
y , f ) , v ≡ ( x , y , f ) be the three corresponding vanishing points respectively . The orthocenter of the triangle with vertices in the three vanishing
points is the intersection of the optical axis and the image plane . Curvilinear and reverse perspective ( edit ) A curvilinear perspective is a drawing with
either 4 or 5 vanishing points . In 5 - point perspective the vanishing points are mapped into a circle with 4 vanishing points at the cardinal headings N , W ,
S , E and one at the circle 's origin . A reverse perspective is a drawing with vanishing points that are placed outside the painting with the illusion that
they are `` in front of '' the painting . Single point perspective projection . Double point perspective projection .
</item 6>

<item 7>
The Geographic or Terrestrial North Pole is the northernmost point on Earth, where the planet’s rotation axis meets its surface, opposite the South Pole. It
lies at 90° north latitude and defines true north. All directions from it lead south, and all lines of longitude converge there, so its longitude can be
assigned any value. At the Pole, counterclockwise is east and clockwise is west.
</item 7>

<item 8>
Vanishing point
Vanishing point - wikipedia Vanishing point Jump to : navigation , search For other uses , see Vanishing point ( disambiguation ) . A vanishing point can be
seen at the far end of this railroad . A vanishing point is a point on the image plane of a perspective drawing where the two - dimensional perspective
projections ( or drawings ) of mutually parallel lines in three - dimensional space appear to converge . When the set of parallel lines is perpendicular to a
picture plane , the construction is known as one - point perspective , and their vanishing point corresponds to the oculus , or `` eye point '' , from which the
image should be viewed for correct perspective geometry . Traditional linear drawings use objects with one to three sets of parallels , defining one to three
vanishing points . Part of a series on Graphical projection Planar ( show ) Parallel projection Orthographic projection Multiview projection Axonometric
projection Isometric projection Oblique projection Perspective projection Curvilinear perspective Reverse perspective Views ( show ) 2.
</item 8>

<item 9>
Drawing
Typically this convergence point is somewhere along the horizon , as buildings are built level with the flat surface . When multiple structures are aligned with
each other , such as buildings along a street , the horizontal tops and bottoms of the structures typically converge at a vanishing point . When both the fronts
and sides of a building are drawn , then the parallel lines forming a side converge at a second point along the horizon ( which may be off the drawing paper . )
This is a two - point perspective . Converging the vertical lines to a third point above or below the horizon then produces a three - point perspective . Depth
can also be portrayed by several techniques in addition to the perspective approach above . Objects of similar size should appear ever smaller the further they
are from the viewer . Thus the back wheel of a cart appears slightly smaller than the front wheel . Depth can be portrayed through the use of texture . As the
texture of an object gets further away it becomes more compressed and busy , taking on an entirely different character than if it was close . Depth can also be
portrayed by reducing the contrast in more distant objects , and by making their colors less saturated .
</item 9>

<item 10>
Vanishing point
say D , will have the same vanishing point or converge at the same vanishing points . Mathematically , let q ≡ ( x , y , f ) be a point lying on the image plane
, where f is the focal length ( of the camera associated with the image ) , and let v ≡ ( x / h , y / h , f / h ) be the unit vector associated with q , where h
= √ x + y + f . If we consider a straight line in space S with the unit vector n ≡ ( n , n , n ) and its vanishing point v , the unit vector associated with v
is equal to n , assuming both are assumed to point towards the image plane . When the image plane is parallel to two world - coordinate axes , lines parallel to
the axis which is cut by this image plane will meet at infinity i.e. at the vanishing point . Lines parallel to the other two axes will not form vanishing
points as they are parallel to the image plane . This is one - point perspective .
</item 10>

<item 11>
Earth’s axis wanders through periodic and irregular motions, including the roughly 435-day Chandler wobble, predicted by Euler. The axis’s surface intersection
is the “instantaneous pole,” but its movement makes it unsuitable as a fixed pole for meter-scale measurements. To anchor coordinates to landforms—despite
tectonic and isostatic change—the IERS and IAU established the International Terrestrial Reference System.
</item 11>

<item 12>
Thunderstorm
In the early 20th century , the term was used as a synonym for cold front . The squall line contains heavy precipitation , hail , frequent lightning , strong
straight line winds , and possibly tornadoes and waterspouts . Severe weather in the form of strong straight - line winds can be expected in areas where the
squall line itself is in the shape of a bow echo , within the portion of the line that bows out the most . Tornadoes can be found along waves within a line echo
wave pattern , or LEWP , where mesoscale low pressure areas are present . Some bow echoes in the summer are called derechos , and move quite fast through large
sections of territory . On the back edge of the rain shield associated with mature squall lines , a wake low can form , which is a mesoscale low pressure area
that forms behind the mesoscale high pressure system normally present under the rain canopy , which are sometimes associated with a heat burst .
</item 12>

<item 13>
Objects in mirror are closer than they appear
Objects in mirror are Closer than they appear - wikipedia Objects in mirror are Closer than they appear Jump to : navigation , search Side - view mirror with
legend Wing mirror on Korean - specification vehicle . Legend in Korean reads `` Objects in mirror are closer than they appear '' . Main article : Wing mirror
The phrase `` objects in ( the ) mirror are closer than they appear '' is a safety warning that is required to be engraved on passenger side mirrors of motor
vehicles in the USA , Canada , Nepal , India and Saudi Arabia . It is present because while these mirrors ' convexity gives them a useful field of view , it
also makes objects appear smaller . Since smaller - appearing objects seem farther away than they actually are , a driver might make a maneuver such as a lane
change assuming an adjacent vehicle is a safe distance behind , when in fact it is quite a bit closer . The warning serves as a reminder to the driver of this
potential problem . Comparison of the real over-the - shoulder view ( green arrow ) and apparent through the passenger side mirror ( sum of red arrows )
evaluation of distance between the driver 's head and the object behind .
</item 13>

<item 14>
Vanishing point
Using perspective pinhole projections , a point on L projected on the image plane will have coordinates defined as , x ′ = f x / z = f d − bz / az y ′ = f y / z
= f c / z This is the parametric representation of the image L ′ of the line L with z as the parameter . When z → − ∞ it stops at the point ( x ′ , y ′ ) = ( −
fb / a , 0 ) on the x ′ axis of the image plane . This is the vanishing point corresponding to all parallel lines with slope − b / a in the plane π . All
vanishing points associated with different lines with different slopes belonging to plane π will lie on the x ′ axis , which in this case is the horizon line .
2 . Let A , B , and C be three mutually orthogonal straight lines in space and v ≡ ( x , y , f ) , v ≡ ( x , y , f ) , v ≡ ( x , y , f ) be the three
corresponding vanishing points respectively .
</item 14>

<item 15>
Vanishing point
5 D Bird 's - eye view Cross section Cutaway drawing Exploded view drawing Fisheye lens Panorama Worm 's - eye view Zoom lens Topics ( show ) 3D projection
Anamorphosis Axonometry Computer graphics Computer - aided design Descriptive geometry Engineering drawing Map projection Picture plane Plans ( drawings )
Projection ( linear algebra ) Projection plane Projective geometry Stereoscopy Technical drawing Vanishing point Video game graphics Viewing frustum Contents (
hide ) 1 Vector notation 2 Theorem 3 Vanishing line 4 Properties of vanishing points 5 Curvilinear and reverse perspective 6 Detection of vanishing points 7
Applications of vanishing points 8 See also 9 References 10 External links Vector notation ( edit ) A 2D construction of perspective viewing , showing the
formation of a vanishing point The vanishing point may also be referred to as the `` direction point '' , as lines having the same directional vector , say D ,
will have the same vanishing point or converge at the same vanishing points .
</item 15>

<item 16>
A graph-theory loop (self-loop or buckle) connects a vertex to itself. Simple graphs exclude loops; conventions distinguish graphs, multigraphs, and
pseudographs. A loop contributes two to an undirected vertex’s degree, or one to both in-degree and out-degree in a directed graph. A one-vertex graph whose
edges are all loops is a bouquet.

In perspective drawing, parallel 3D lines appear to meet at vanishing points: one-, two-, or three-point perspective reflects
</item 16>

<item 17>
Vanishing point
The horizon line is a theoretical line that represents the eye level of the observer . If the object is below the horizon line , its vanishing lines angle up to
the horizon line . If the object is above , they slope down . All vanishing lines end at the horizon line . Properties of vanishing points ( edit ) 1 .
Projections of two sets of parallel lines lying in some plane π appear to converge , i.e. the vanishing point associated with that pair , on a horizon line , or
vanishing line H formed by the intersection of the image plane with the plane parallel to π and passing through the pinhole . Proof : Consider the ground plane
π , as y = c which is , for the sake of simplicity , orthogonal to the image plane . Also , consider a line L that lies in the plane π , which is defined by the
equation ax + bz = d .
</item 17>

<item 18>
“Objects in Mirror Are Closer Than They Appear” is a warning on convex vehicle mirrors, explaining that objects may seem farther away than they are. U.S.
vehicle safety standards specify its wording, placement, and letter size. Related topics include blind spots, visibility, parking sensors, rear-view mirrors,
and the London Underground warning “Mind the gap.” “Objects in Mirror” is also an Iranian film.
</item 18>

<item 19>
Vanishing point
With the assumption that the environment consists of objects with only parallel or perpendicular sides , also called Lego - land , using vanishing points
constructed in a single image of the scene they recovered the 3D geometry of the scene . Similar ideas are also used in the field of robotics , mainly in
navigation and autonomous vehicles , and in areas concerned with object detection . See also ( edit ) Graphical projection References ( edit ) ^ Jump up to :
Kirsti Andersen ( 2007 ) Geometry of an Art , p. xxx , Springer , ISBN 0 - 387 - 25961 - 9 ^ Jump up to : B. Caprile , V. Torre ( 1 ) `` Using Vanishing Points
for Camera Calibration '' , International Journal of Computer Vision , Volume 4 , Issue 2 , pp. 127 - 139 , March 1990 Jump up ^ H. Ditton ( 1712 ) Treatise on
Perspective , p 45 Jump up ^ S.T. Barnard ' Interpreting Perspective Images `` , Artificial Intelligence 21 , 1983 , pp.
</item 19>

<item 20>
Vanishing point
A , B , C , D and V are points on the image , their separation given in pixels ; A ' , B ' , C ' and D ' are in the real world , their separation in metres . In
( 1 ) , the width of the side street , W is computed from the known widths of the adjacent shops . In ( 2 ) , the width of only one shop is needed because a
vanishing point , V is visible . Camera calibration : The vanishing points of an image contain important information for camera calibration . Various
calibration techniques have been introduced using the properties of vanishing points to find intrinsic and extrinsic calibration parameters . 3D reconstruction
: A man - made environment has two main characteristics -- several lines in the scene are parallel , and a number of edges present are orthogonal . Vanishing
points aid in comprehending the environment . Using sets of parallel lines in the plane , the orientation of the plane can be calculated using vanishing points
. Torre and Coelho performed extensive investigation in the use of vanishing points to implement a full system .
</item 20>
=== END ITEM id=8f3bd9fc8d2a4f0e ===

=== ITEM id=ef156e209961df19 ===
Gold sentences and facts:
Sentence 0: The Country Music Hall of Fame and Museum in Nashville , Tennessee , is one of the world 's largest museums and research centers dedicated to the preservation and interpretation of American vernacular music . Chartered in 1964 , the museum has amassed one of the world 's most extensive musical collections .
  Fact 0.0: The Country Music Hall of Fame and Museum is in Nashville, Tennessee.
  Fact 0.1: The Country Music Hall of Fame and Museum is one of the world's largest museums dedicated to the preservation and interpretation of American vernacular music.
  Fact 0.2: The Country Music Hall of Fame and Museum is one of the world's largest research centers dedicated to the preservation and interpretation of American vernacular music.
  Fact 0.3: The Country Music Hall of Fame and Museum was chartered in 1964.
  Fact 0.4: The Country Music Hall of Fame and Museum has amassed one of the world's most extensive musical collections.
Sentence 1: Country Music Hall of Fame and Museum Established 1961 ( 1961 ) Location 222 5th Ave S Nashville , Tennessee 37203 Type Hall of fame Visitors 1.1 million in 2015 Director Kyle Young Website www.countrymusichalloffame.org
  Fact 1.0: The Country Music Hall of Fame and Museum was established in 1961.
  Fact 1.1: The Country Music Hall of Fame and Museum is located at 222 5th Ave S, Nashville, Tennessee 37203.
  Fact 1.2: The type of the Country Music Hall of Fame and Museum is Hall of fame.
  Fact 1.3: The Country Music Hall of Fame and Museum had 1.1 million visitors in 2015.
  Fact 1.4: The director of the Country Music Hall of Fame and Museum is Kyle Young.
  Fact 1.5: The website of the Country Music Hall of Fame and Museum is www.countrymusichalloffame.org.

Retrieved items:
<item 1>
Country Music Hall of Fame and Museum
In addition to the galleries , the museum has the 776 - seat CMA Theater , the Taylor Swift Education Center , and multi-purpose event rental spaces . Other
historic properties of the Country Music Hall of Fame and Museum include the letterpress operation Hatch Show Print ( located inside the museum ) and Historic
RCA Studio B ( located on Music Row ) , Nashville 's oldest surviving recording studio , where recordings by Elvis Presley , Dolly Parton , Waylon Jennings ,
and many others were made . The Country Music Hall of Fame and Museum has developed multiple platforms to make its collection accessible to a wider audience .
From weekly instrument demonstrations to its flagship songwriting program for schools , Words & Music , the museum offers an aggressive schedule of educational
programs . The museum also operates CMF Records , a Grammy - winning re-issue label ( The Complete Hank Williams and Night Train to Nashville : Music City
Rhythm & Blues , 1945 - 1970 ) ; and CMF Press , a book publishing arm that releases exhibit - related books in cooperation with Vanderbilt University Press and
other major trade publishing houses .
</item 1>

<item 2>
Country Music Hall of Fame and Museum
Nearly 200,000 sound recordings , including an estimated 98 % of all pre-World War II country recordings released commercially Approximately 500,000 photographs
More than 30,000 moving images on film , video and digital formats , including Glen Campbell narrating the history of country music ; rare documentary footage
of a father and son buck - dancing at the 1932 Old - time Fiddlers ' Convention in Star , North Carolina ; and archival footage featuring Hall of Fame members
the Jordanaires , the Louvin Brothers , Patsy Montana , Webb Pierce , Marty Robbins , Jimmie Rodgers , and Carl Smith . Hundreds of historic musical instruments
, featuring Mother Maybelle Carter 's Gibson L - 5 , Earl Scruggs 's banjo , Bob Wills 's fiddle , and Bill Monroe 's mandolin .
</item 2>

<item 3>
Country Music Hall of Fame and Museum
Similarly , modular exhibit stations and vinyl floors evoke a recording studio environment on the Second Floor . Architect : Tuck - Hinton Architects , PLC
Exhibit Designer : Ralph Appelbaum Associates Inc .
</item 3>

<item 4>
Graph query row:
entity: Country Music Hall of Fame and Museum
location_path: ['Country Music Hall of Fame and Museum', 'Nashville', 'Tennessee']
</item 4>

<item 5>
Country Music Hall of Fame and Museum
Contents ( hide ) 1 History of the museum 2 Current museum 3 The Country Music Hall of Fame 4 The Museum collection 5 Architecture and design 6 Timeline 7
Senior leadership 8 See also 9 Further reading 10 References 11 External links History of the museum ( edit ) The Country Music Hall of Fame and Museum is one
of the world 's largest and most active popular music research centers and the world 's largest repository of country music artifacts . Early in the 1960s , as
the Country Music Association 's campaign to publicize country music was accelerating , CMA leaders determined that a new organization was needed to operate a
country music museum and to carry out research and education activities beyond CMA 's scope as a trade organization . Toward this end , the nonprofit Country
Music Foundation ( CMF ) was chartered by the state of Tennessee in 1964 to collect , preserve , and publicize information and artifacts relating to the history
of country music . Through CMF , industry leaders raised money to build the Country Music Hall of Fame and Museum , which opened on April 1 , 1967 .
</item 5>

<item 6>
Rock and Roll Hall of Fame
Sam Phillips of Sun Studios fame and many others were stunned and disappointed that it ended up in Cleveland . `` The hall of fame should 've been in Memphis ,
certainly , '' wrote Peter Guralnick , author of an acclaimed two - volume Elvis Presley biography . Cleveland may also have been chosen as the organization 's
site because the city offered the best financial package . As The Plain Dealer music critic Michael Norman noted , `` It was $65 million ... Cleveland wanted it
here and put up the money . '' Co-founder Jann Wenner later said , `` One of the small sad things is we did n't do it in New York in the first place , '' but
then added , `` I am absolutely delighted that the Rock and Roll Hall of Fame and Museum is in Cleveland . '' During early discussions on where to build the
Hall of Fame and Museum , the Foundation 's board considered the Cuyahoga River . Ultimately , the chosen location was along East Ninth Street in downtown
Cleveland by Lake Erie , east of Cleveland Stadium .
</item 6>

<item 7>
Country Music Hall of Fame and Museum
The Country Music Hall of Fame ( edit ) Membership in the Country Music Hall of Fame , the highest honor a country music professional can receive , is extended
to performers , songwriters , broadcasters , musicians , and executives in recognition of their contributions to the development of country music . The Country
Music Hall of Fame honor was created in 1961 by the Country Music Association ( CMA ) ; the first inductees were Hank Williams , Jimmie Rodgers , and Fred Rose
. Roy Acuff , the first living artist to join the Hall of Fame , was elected in 1962 . The most recent inductees ( class of 2017 ) are Jerry Reed , Don Schlitz
and Alan Jackson . Over the Hall of Fame 's history , the number of new members inducted each year has varied from one to twelve ( no nominee was inducted in
1963 , no candidate having received sufficient votes ) . The election procedure is as follows : A small CMA nominating committee drafts slates of candidates
from each category ; categories have been defined variously over the years .
</item 7>

<item 8>
Country Music Hall of Fame and Museum
Nashville Post . February 17 , 2015 . Retrieved January 19 , 2016 . External links ( edit ) Wikimedia Commons has media related to Country Music Hall of Fame
and Museum . Official website ( hide ) Nashville landmarks Existing AT&T Building Belmont Mansion Bicentennial Capitol Mall State Park Bluebird Café Bridgestone
Arena Centennial Park Cheekwood Country Music Hall of Fame First Tennessee Park Fort Nashborough Fort Negley Frist Center for the Visual Arts Gaylord Opryland
Resort Grand Ole Opry Greer Stadium The Hermitage Life & Casualty Tower Memorial Gymnasium Music City Center Nashville City Cemetery Nashville International
Airport Nashville Zoo at Grassmere Nissan Stadium Parthenon Ryman Auditorium Schermerhorn Symphony Center John Seigenthaler Pedestrian Bridge Tennessee
Performing Arts Center Tennessee State Capitol Tennessee State Museum Tennessee Tower Union Station Vanderbilt Stadium Former Opryland USA Starwood Amphitheatre
Sulphur Dell Coordinates : 36 ° 09 ′ 29.80 '' N 86 ° 46 ′ 34.18 '' W ﻿ / ﻿ 36.1582778 ° N 86.7761611 ° W ﻿ / 36.
</item 8>

<item 9>
Country Music Hall of Fame and Museum
Award recipients are determined through a two - stage balloting process ; the first round of voting narrows each category to five candidates ; the second round
selects winners . The large select committee of electors that votes on Hall of Fame membership is composed of CMA members who have participated in the country
music industry for at least ten years . New Hall of Fame members receive special recognition in ceremonies at the Country Music Hall of Fame and Museum . Bas -
relief portraits cast in bronze honoring each Hall of Fame member were originally displayed at the Tennessee State Museum in downtown Nashville until the
Country Music Hall of Fame and Museum opened its own building in April 1967 ; in this barn - roofed facility at the head of Music Row , the bronze plaques
comprised a special exhibit . Today the plaques are displayed in a seventy - foot - high rotunda at the museum 's enlarged downtown Nashville facility . The
museum collection ( edit ) The museum 's archival and library storage , allows for the cultivation of the museum 's collection and includes more than 2.5
million artifacts .
</item 9>

<item 10>
Country Music Hall of Fame and Museum
1582778 ° N 86.7761611 ° W ﻿ / 36.1582778 ; - 86.7761611 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Country_Music_Hall_of_Fame_and_Museum&oldid=817101743 '' Categories : American country music American music awards
Music halls of fame Halls of fame in Tennessee Music museums in Tennessee Museums in Nashville , Tennessee Institutions accredited by the American Alliance of
Museums Organizations established in 1964 Museums established in 1967 1961 establishments in Tennessee Country Music Hall of Fame inductees Hidden categories :
Use mdy dates from October 2017 Articles needing additional references from May 2016 All articles needing additional references Coordinates on Wikidata Talk
Contents About Wikipedia Deutsch Español فارسی Français 한국어 Bahasa Indonesia Italiano Nederlands 日本 語 Norsk Русский Simple English Svenska 中文 Edit links This
page was last edited on 26 December 2017 , at 04 : 35 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may
apply .
</item 10>

<item 11>
Country Music Hall of Fame and Museum
Thousands of items of clothing worn by country artists , including Hank Snow 's `` Golden Rocket '' Nudie suit , Jim Reeves 's tuxedo jacket , Gram Parsons 's
Nudie suit , Patsy Cline 's cocktail dress , Hank Williams 's Nudie suit , Johnny Cash 's black suit from The Johnny Cash Show , and the dress Carrie Underwood
wore when she won American Idol . Oral histories , scrapbooks , correspondence , fan club newsletters , sheet music , periodicals and books . Iconic Vehicles :
Elvis Presley 's 1960 `` Solid Gold '' Cadillac limousine , Webb Pierce 's 1962 Pontiac Bonneville convertible , and Jerry Reed 's 1980 Pontiac Trans Am from
Smokey and the Bandit II . Architecture and design ( edit ) When viewed from the air , the building forms a massive bass clef . The point on the sweeping arch
of the building suggests the tailfin of a 1959 Cadillac sedan . The building 's front windows resemble piano keys .
</item 11>

<item 12>
Country Music Hall of Fame and Museum
Current museum ( edit ) To become more accessible , in May 2001 the Country Music Hall of Fame and Museum moved to a new , 130,000 - square - foot ( 12,000 m )
facility in the heart of downtown Nashville 's arts and entertainment district . In 2014 , the museum unveiled a $100 million expansion , doubling its size to
350,000 square feet of galleries , archival storage , education classrooms , retail stores , and special event space . In the museum 's core exhibition , Sing
Me Back Home : A Journey Through Country Music , visitors are immersed in the history and sounds of country music , its origins and traditions , and the stories
and voices of many of its architects . The story is revealed through artifacts , photographs , and text panels , recorded sound , vintage video , and
interactive touchscreens . Sing Me Back Home is enhanced by numerous , rotating limited - engagement exhibits . The new ACM Gallery and the Dinah and Fred
Gretsch Family Gallery offer visitors a hands - on immersion into today 's country music with artifacts from today 's country stars and a series of technology -
enhanced activities .
</item 12>

<item 13>
Country Music Hall of Fame and Museum
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 13>

<item 14>
Country Music Hall of Fame and Museum
The building 's front windows resemble piano keys . The tower on top of the Rotunda that extends down the Hall of Fame is a replica of the distinctive diamond -
shaped WSM radio tower , which was originally built in 1932 just south of Nashville and is still in operation . The Rotunda itself is replete with symbolic
architectural elements . For example , the exterior of this cylindrical structure can be viewed variously as a drum kit , a rural water tower , or grain silo .
The four disc tiers of the Rotunda 's roof evoke the evolution of recording technology -- the 78 , the vinyl LP , the 45 , and the CD . Stone bars on the
Rotunda 's outside wall symbolize the notes of the Carter Family 's classic song `` Will the Circle Be Unbroken , '' while the title of the song rings the
interior of the structure . The Hall of Fame member 's plaques housed within the Rotunda are reminiscent of notes on a musical staff .
</item 14>

<item 15>
Country Music Hall of Fame and Museum
Country Music Hall of Fame and museum - wikipedia Country Music Hall of Fame and museum Jump to : navigation , search This article needs additional citations
for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2016 ) (
Learn how and when to remove this template message ) Country Music Hall of Fame and Museum Established 1961 ( 1961 ) Location 222 5th Ave S Nashville ,
Tennessee 37203 Type Hall of fame Visitors 1.1 million in 2015 Director Kyle Young Website www.countrymusichalloffame.org The Country Music Hall of Fame and
Museum in Nashville , Tennessee , is one of the world 's largest museums and research centers dedicated to the preservation and interpretation of American
vernacular music . Chartered in 1964 , the museum has amassed one of the world 's most extensive musical collections .
</item 15>

<item 16>
Country Music Hall of Fame and Museum
Timeline ( edit ) 1961 : Country Music Association established the Country Music Hall of Fame 1964 : CMA chartered the not - for - profit Country Music
Foundation ( CMF ) , which operates the Country Music Hall of Fame and Museum 1967 : Country Music Hall of Fame and Museum opened on Music Row 1987 : Museum
earned accreditation from the American Alliance of Museums 2000 : December 31 , museum closed its doors on Music Row 2001 : May 17 , museum opened in downtown
Nashville 2013 : October 12 , Hatch Show Print opened to the public 2014 : New expansion opened , more than doubling the size of the building 2015 : For the
first time , the museum had more than one million visitors in a calendar year Senior leadership ( edit ) Kyle Young , CEO Sharon Brawner , Senior Vice President
of Marketing and Sales Carolyn Tate , Senior Vice President of Museum Services Nina Burghard , Senior Vice President of Financial Services and Operations Lisa
Purcell , Vice President of Development See also ( edit ) Country music portal List of Country Music Hall of Fame inductees Further reading ( edit ) The Country
Music Hall of Fame & Museum .
</item 16>

<item 17>
Country Music Hall of Fame and Museum
Located at the head of Music Row , the museum was erected on the site of a small Nashville city park . At this point , artifacts began to be displayed and a
small library was begun in a loft above one of the museum 's galleries . Early in the 1970s the basement of the museum building was partially complete , and
library expansion began , embracing not only recordings but also books and periodicals , sheet music and songbooks , photographs , business documents , and
other materials . At the outset , CMA staff had run the museum , but by 1972 the museum ( already governed by its own independent board of directors ) acquired
its own small staff , which has steadily increased to over 150 full - time professionals . Building expansion took place in 1974 , 1977 , and 1984 to store and
display the museum 's growing collection of costumes , films , historic cars , musical instruments , and other artifacts . An education department was created
to conduct ongoing programs with Middle Tennessee schools , an oral history program was begun , and a publications department was launched to handle books , as
well as the Journal of Country Music .
</item 17>

<item 18>
Rock and Roll Hall of Fame
The museum was dedicated on September 1 , 1995 , with the ribbon being cut by an ensemble that included Yoko Ono and Little Richard , among others , before a
crowd of more than 10,000 people . The following night an all - star concert was held at the stadium . It featured Chuck Berry , Bob Dylan , Al Green , Jerry
Lee Lewis , Aretha Franklin , Bruce Springsteen , Iggy Pop , John Fogerty , John Mellencamp , and many others . In addition to the Hall of Fame inductees , the
museum documents the entire history of rock and roll , regardless of induction status . Hall of Fame inductees are honored in a special exhibit located in a
wing that juts out over Lake Erie . Economic impact ( edit ) Since 1986 , the Rock and Roll Hall of Fame has selected new inductees .
</item 18>

<item 19>
Country Music Hall of Fame and Museum
Nashville , Tenn. : Country Music Foundation , 1990 . N.B. : The structure as described in this document is the original one which had opened in 1967 ; the book
( amply ill . in b&w and col . ) describes the work , collections , etc. of the center 's Hall of Fame , Museum ( which includes a library ) , and recording
studio , and also gives an account of the development and various aspects of the country music industry . ISBN 0 - 915608 - 12 - X References ( edit ) ^ Jump up
to : `` About '' . Country Music Hall of Fame . Retrieved January 14 , 2016 . Jump up ^ McCall , Michael ( 2012 ) . The Encyclopedia of Country Music Second
Edition . Oxford University Press . pp. 105 -- 106 . ISBN 0195395638 . Jump up ^ `` Home '' . Studio B. Retrieved August 26 , 2017 . Jump up ^ `` Country Music
Hall of Fame promotes four to VP roles '' . Nashville Post .
</item 19>

<item 20>
Country Music Hall of Fame and Museum
Solid , earthy materials native to the Mid-South -- wood , concrete , steel , and stone -- were used in the building 's construction as a reminder of the music
's strong roots in the lives of working Americans . Georgia yellow pine adorns the floors of the Conservatory and is also found in the Hall of Fame Rotunda the
Ford Theater . Crab Orchard Stone from the East Tennessee mountains lend a homey , rustic touch to the Conservatory 's `` front porch '' atmosphere and is also
found on the Rotunda 's walls . The large steel beams supporting the Conservatory 's glass ceiling and walls conjure up images of rural railroad bridges . In
another transportation metaphor , the cascading water along the Grand Staircase calls to mind the mighty rivers that have inspired so much of our nation 's
music and have physically connected musicians in various regions of the nations . Musical symbolism continues within the museum galleries . Hardwood floors ,
curtain - like exhibit - case fronts , and low hanging lights suspended by cables create the backstage atmosphere of the Third Floor . Similarly , modular
exhibit stations and vinyl floors evoke a recording studio environment on the Second Floor .
</item 20>
=== END ITEM id=ef156e209961df19 ===

=== ITEM id=7bd2385d2b398642 ===
Gold sentences and facts:
Sentence 0: `` Knightfall '' is a 1993 - 1994 Batman story arc published by DC Comics . It consists of a trilogy of storylines that ran from 1993 to 1994 , consisting of `` Knightfall '' , `` Knightquest '' , and `` KnightsEnd '' . The story takes place over approximately six months . Bruce Wayne ( Batman ) suffers burnout and is systematically assaulted and crippled by a `` super steroid '' - enhanced genius named Bane . Wayne is replaced as Batman by an apprentice named Jean - Paul Valley ( a.k.a. Azrael ) , who becomes increasingly violent and unstable , tarnishing Batman 's reputation . Eventually , Wayne is healed through paranormal means , and reclaims his role as Batman .
  Fact 0.0: 'Knightfall' is a 1993-1994 Batman story arc published by DC Comics.
  Fact 0.1: Knightfall consists of a trilogy of storylines that ran from 1993 to 1994.
  Fact 0.2: The trilogy consists of 'Knightfall', 'Knightquest', and 'KnightsEnd'.
  Fact 0.3: The story takes place over approximately six months.
  Fact 0.4: Bruce Wayne (Batman) suffers burnout.
  Fact 0.5: Bruce Wayne (Batman) is systematically assaulted and crippled by a 'super steroid'-enhanced genius named Bane.
  Fact 0.6: Wayne is replaced as Batman by an apprentice named Jean-Paul Valley (a.k.a. Azrael).
  Fact 0.7: Jean-Paul Valley becomes increasingly violent and unstable.
  Fact 0.8: Jean-Paul Valley tarnishes Batman's reputation.
  Fact 0.9: Eventually, Wayne is healed through paranormal means.
  Fact 0.10: Eventually, Wayne reclaims his role as Batman.

Retrieved items:
<item 1>
Batman: Knightfall
When Bruce finally returns for good , he wears a sturdier , all - black Batsuit made of Kevlar ( inspired by the costume of the Tim Burton Batman films ) , and
drives a new , state - of - the - art Batmobile . He fights former Soviet agents Colonel Vega ( who teamed with Asp in `` Knightquest : The Search '' ) ,
KGBeast , and Dark Rider , in order to foil a plot to nuke Gotham City with a device the size and shape of a baseball . ( Troika is the Russian word for `` trio
'' . ) The saga also shows how Batman makes changes to his life as Bruce Wayne , his relationships with his `` family '' , plans to live without Alfred , and
copes with the decision of making Jean - Paul his replacement . Nightwing : Alfred 's return ( edit ) A one - shot that features the return of Alfred after his
resignation during `` KnightQuest : The Search '' . It has Nightwing going to England in order to track Alfred down . Azrael ( edit ) Main article : Azrael (
comic book ) A new series following Jean - Paul Valley was begun in April 1995 , titled Azrael .
</item 1>

<item 2>
Batman: Knightfall
Bruce then opens a hatch to the outside , which covered the very hole he fell into as a child , allowing sunlight to enter the night lenses in Jean - Paul 's
helmet . After being momentarily blinded , Jean - Paul removes his cowl , sees Bruce standing over him in the original Batman costume and concedes defeat ,
saying `` You are the Batman ... You 've always been the Batman ... and I am nothing ... '' Bruce comforts Jean - Paul , who leaves to wander the streets of
Gotham , homeless and destitute . Bruce decides not to take Jean - Paul to the police because it was his decision to make Jean - Paul the Batman , leading to
his subsequent breakdown . `` KnightsEnd '' was collected into a trade paperback about a year later . Originally released as Batman : KnightsEnd , recent
editions retitled it as Knightfall Volume 3 . Aftermath ( edit ) `` Prodigal '' ( edit ) Dick Grayson assuming the role of Batman during the `` Prodigal ''
storyline from Batman # 513 ( Dec. 1994 ) , a homage to Dick 's first appearance as Robin in Detective Comics # 38 ( 1940 ) . Art by Mike Gustovich .
</item 2>

<item 3>
Batman: Knightfall
During the breakout at Arkham Asylum , Batman and Robin both wear a black arm band with the S - shield engraved on it . The two stories involved DC Comics 's
most prominent characters . Similar stories followed for Green Lantern , Wonder Woman , Aquaman , and Green Arrow , with Green Lantern Hal Jordan being driven
insane and replaced with Kyle Rayner , a new Wonder Woman being appointed by Hippolyta , Aquaman losing his hand , and Green Arrow dying in a plane crash as his
long - lost son took over the role . In the opening of the novelisation , KnightFall , Dennis O'Neil stated that part of the reason `` Knightfall '' was written
was due to the recent popularity of more `` ruthless '' heroes such as the Terminator and James Bond in films , as editors were starting to wonder if readers
would prefer a Batman who was willing to kill his opponents . During DC vs. Marvel , Bane attempts to break Captain America 's back in a fight in a similar
maneuver , but is caught off - guard when Captain America 's shield returns to its owner to strike Bane in the back of the head and knock him out .
</item 3>

<item 4>
Batman: Knightfall
Their investigation leads them to the Caribbean and then Great Britain . Kinsolving 's brother - by - adoption Benedict Asp kidnapped her to use her special
powers to kill people at a distance . Asp demonstrates this new form of mass murder on a small English village . When Bruce Wayne finds Kinsolving , he finds
himself caught in the middle of a telekinetic tug - of - war between Asp and Kinsolving . The battle climaxes with her refocusing her energy to defeat Asp ; as
a side effect of the energy , Bruce 's broken spine becomes healed . However , the drugs forced onto her by Asp , combined with the effects of the fight with
Asp , reduce her mind to that of a child as Shondra 's traumatised mind regresses to the past to escape her unhappy present , and Wayne reluctantly puts her
into a mental institution . Bruce eventually leaves England to return home to a civilian life in Gotham , but Alfred remains in England , not wanting to see
Bruce Wayne damage his body further . He does not return to Gotham until a while later , when Dick Grayson persuades him to do so in later issues .
</item 4>

<item 5>
Batman: Knightfall
It consists of a trilogy of storylines that ran from 1993 to 1994 , consisting of `` Knightfall '' , `` Knightquest '' , and `` KnightsEnd '' . The story takes
place over approximately six months . Bruce Wayne ( Batman ) suffers burnout and is systematically assaulted and crippled by a `` super steroid '' - enhanced
genius named Bane . Wayne is replaced as Batman by an apprentice named Jean - Paul Valley ( a.k.a. Azrael ) , who becomes increasingly violent and unstable ,
tarnishing Batman 's reputation . Eventually , Wayne is healed through paranormal means , and reclaims his role as Batman . `` Knightfall '' resulted in long -
term ramifications for the Batman continuity , as Batman 's trust from the police , the public , and fellow superheroes had to be rebuilt , due to Azrael 's
violence . Additionally , Wayne realizes the peril and burden of attempting to work in solitude , leading to the eventual creation of the modern incarnation of
the Batman family . The events of Knightfall also led to the resignation of Wayne 's loyal butler , Alfred Pennyworth .
</item 5>

<item 6>
Batman: Knightfall
After this encounter , Bane 's men assault Batman before he himself makes his move and attacks him at Wayne Manor , his home as his alter - ego -- by this time
; Bane had deduced the secret identity of Batman . The fight between Bruce Wayne and Bane is detailed in Batman # 497 . By this time , Batman is so exhausted
from the exertion of catching the escaped criminals that he can not even defend himself ; Bane beats him mercilessly before breaking Wayne 's back over his knee
inside the Batcave below the manor , symbolically `` breaking '' Batman . Bane takes the grievously - wounded Wayne ( still costumed in the Batman outfit )
downtown to Gotham Square and throws him from a rooftop to demonstrate his superiority to the populace . Quick action by Robin and Alfred spares Batman 's life
, but at great cost - he is left a paraplegic . With Batman incapacitated , Bane assumes control of Gotham City 's underworld and takes over several illegal
operations within it . After his defeat , Bruce Wayne enlists the aid of Dr.
</item 6>

<item 7>
Batman: Knightfall
After his defeat , Bruce Wayne enlists the aid of Dr. Shondra Kinsolving to rehabilitate him and asks Jean - Paul Valley to take up the mantle of Batman so that
Gotham has a protector . Tim Drake argues with Bruce to allow Dick Grayson ( the former Robin and then - current Nightwing ) to become Batman , as he is more
experienced and mentally competent . Bruce replies that Grayson has his own responsibilities and would only take up the mantle of the Bat reluctantly ( Dick
later expressed resentment at not being asked to stand in as Batman ) . Bruce 's rationale for this decision is revealed in later issues - secretly , he does
not want Dick to have to face Bane , as he knows Dick 's character will compel him to try . Indeed , Bruce gives Jean - Paul strict orders never to engage Bane
in combat -- and when Jean - Paul does face Bane , only his modified gloves save Jean - Paul from being thrown to his death .
</item 7>

<item 8>
Batman: Knightfall
Art by Mike Gustovich . Bruce reaffirms his partnership with Tim , resolving the tension caused by Bruce 's unwillingness to accept help during the Arkham
prison break . Bruce passes the mantle of Batman to Grayson so he can re-evaluate what it will take to restore his aura of invincibility . This begins the
Prodigal storyline , a reference to Dick Grayson essentially being Bruce 's prodigal son ; Bruce had adopted Dick after his parents were murdered . Because of
the events of the entire arc , considerable time passes before Commissioner Gordon restores his trust in the idea of a Batman working for good . Gordon can tell
that he is not looking at the original Batman ( based on Jean - Paul 's costume and Dick 's height , and the fact that Jean - Paul was more than ready to kill
people ) , and he refuses to place blind trust in a costume after spending so long learning to trust the man .
</item 8>

<item 9>
Batman: Knightfall
In the climax to Year One of Injustice : Gods Among Us , Superman confronts Batman in the Batcave as Batman is downloading the formula to a pill that can grant
the user superhuman strength and durability , stolen from the Fortress of Solitude . While Superman does not want to kill Batman , he chooses to paralyze him by
breaking his back in a similar fashion to Bane ( albeit by standing on Batman 's back instead of slamming him over his knee as Bane did ) . This puts Batman out
of commission for much of Year Two as he heals . Reception ( edit ) IGN Comics # 15 ranked Batman : Knightfall Part One - Broken Bat on a list of the 25
greatest Batman graphic novels , saying : `` What makes ' Knightfall , Part One ' so memorable is not the actually snapping of Batman 's back . It 's the quick
fall into despair that proves most shocking . The ending is a foregone conclusion as Batman is worn down both physically and mentally . The Batman 's spirit is
broken before his vertebrae and that 's a feat you 'll never see accomplished anywhere else . ''
</item 9>

<item 10>
Batman: Knightfall
Returning to Gotham , Bruce meets with Tim . Even though Jean - Paul disobeyed Bruce 's order to refrain from attacking Bane , Bruce is sufficiently impressed
with Jean - Paul 's results . Bruce decides to retire and allow Jean - Paul to continue as Batman . But when Robin tells Bruce of the circumstances surrounding
Abattoir 's death , Bruce sneaks into the Batcave and demands that Jean - Paul step down . Jean - Paul refuses and tells Bruce to leave the cave and never come
back . To rehabilitate his skills due to his lost reflexes after so long out of action , Bruce asks the famed assassin Lady Shiva to retrain him ( using a mask
to conceal his identity and arguing that she will do it for the same reason that she does anything ; it might be interesting ) . Instead , Shiva pits Bruce
against several vengeful expert martial artists , having killed their master while wearing a distinctive tengu mask that carries a motif of a bat that she
subsequently gives to Batman . Shiva 's caveat is that these attacks will continue indefinitely until Bruce Wayne breaks his vow to never kill .
</item 10>
=== END ITEM id=7bd2385d2b398642 ===

=== ITEM id=829e1e40be84f65a ===
Gold sentences and facts:
Sentence 0: Orlando Brown (born December 4, 1987) is an American actor, voice actor, rapper and singer.
  Fact 0.0: Orlando Brown was born on December 4, 1987.
  Fact 0.1: Orlando Brown is an American actor.
  Fact 0.2: Orlando Brown is a voice actor.
  Fact 0.3: Orlando Brown is a rapper.
  Fact 0.4: Orlando Brown is a singer.
Sentence 1:  He is best known for his role as Eddie Thomas in "That's So Raven", 3J Winslow in "Family Matters", Tiger in "Major Payne", Max in "Two of a Kind", Damey Wayne in the short-lived Waynehead, Dobbs in "Max Keeble's Big Move", and Frankie in "Eddie's Million Dollar Cook Off".
  Fact 1.0: Orlando Brown is best known for his role as Eddie Thomas in "That's So Raven".
  Fact 1.1: Orlando Brown is best known for his role as 3J Winslow in "Family Matters".
  Fact 1.2: Orlando Brown is best known for his role as Tiger in "Major Payne".
  Fact 1.3: Orlando Brown is best known for his role as Max in "Two of a Kind".
  Fact 1.4: Orlando Brown is best known for his role as Damey Wayne in the short-lived Waynehead.
  Fact 1.5: Orlando Brown is best known for his role as Dobbs in "Max Keeble's Big Move".
  Fact 1.6: Orlando Brown is best known for his role as Frankie in "Eddie's Million Dollar Cook Off".
Sentence 2: Family Matters is an American sitcom which originated on ABC from September 22, 1989 to May 9, 1997, before moving to CBS from September 19, 1997 to July 17, 1998.
  Fact 2.0: Family Matters is an American sitcom.
  Fact 2.1: Family Matters originated on ABC.
  Fact 2.2: Family Matters originated on ABC from September 22, 1989 to May 9, 1997.
  Fact 2.3: Family Matters moved to CBS after its ABC run.
  Fact 2.4: Family Matters was on CBS from September 19, 1997 to July 17, 1998.
Sentence 3:  A spin-off of "Perfect Strangers," the series revolves around the Winslow family, a middle-class African American family living in Chicago, Illinois.
  Fact 3.0: Family Matters is a spin-off of "Perfect Strangers."
  Fact 3.1: Family Matters revolves around the Winslow family.
  Fact 3.2: The Winslow family is a middle-class African American family.
  Fact 3.3: The Winslow family lives in Chicago, Illinois.

Retrieved items:
<item 1>
Friends of the People
Friends of the People is an American sketch comedy television series.

 It was slated to premiere on TruTV in summer 2014, but was pushed to October 28, 2014, as part of the network's shift in their programming direction.

 Many of the cast members (Jennifer Bartels, Jermaine Fowler, and Lil Rel Howery) were originally reported to be cast members of a planned revival of In Living
Color which never materialized.

 The show's first season consists of 10 episodes.

 This makes it the network's first sketch comedy show.

 The series holds a TV-14 rating, though select episodes are rated TV-MA--also a first for the truTV network.
</item 1>

<item 2>
Drew Sidora
Drew Sidora Jordan (born May 1, 1985), better known by her stage name Drew Sidora, is an American actress and singer known for her recurring role as Chantel in
the Disney Channel Original Series "That's So Raven", also as Lucille "Lucy" Avila in the 2006 movie "Step Up" and starred as Tionne Watkins in the VH1 TLC
biographical film "".

 She is also known for portraying a fictionalized version of herself on the BET comedy-drama television series "The Game".
</item 2>

<item 3>
Alan Tudyk
Alan Wray Tudyk ( ; born March 16, 1971) is an American actor and voice actor known for his roles as Hoban "Wash" Washburne in the space western television
series "Firefly" and movie "Serenity", Alpha in the science fiction TV series "Dollhouse", Tucker McGee in "Tucker & Dale vs. Evil", Steve the Pirate in "", and
Wat in "A Knight's Tale".

 He also co-starred on the ABC sitcom "Suburgatory".

 Tudyk had a supporting role in the film "42" as baseball manager Ben Chapman and voiced roles in every Walt Disney Animation Studios film to date starting with
"Wreck-It Ralph".

 He has also featured in the web series "Con Man" and the films "" and "Rogue One: A Star Wars Story".
</item 3>

<item 4>
The Simpsons Spin-Off Showcase
"The Simpsons Spin-Off Showcase" is the twenty-fourth episode of the eighth season of "The Simpsons".

 It originally aired on the Fox network in the United States on May 11, 1997.

 The episode centers on fictional pilot episodes of non-existent television series derived from "The Simpsons", and is a parody of the tendency of networks to
spin off characters from a hit series.

 As such it includes references to many different TV series.

 The first fictional spin-off is "Chief Wiggum P.I.", a cop-drama featuring Chief Wiggum and Seymour Skinner.

 The second is "The Love-matic Grampa", a sitcom featuring Moe Szyslak who receives dating advice from Abraham Simpson, whose ghost is possessing a love testing
machine.

 The final segment is "The Simpson Family Smile-Time Variety Hour", a variety show featuring the Simpson family except for Lisa, who has been replaced.
</item 4>

<item 5>
Kellie Shanygne Williams
Kellie Shanygne Williams (born March 22, 1976) is an American actress.

 She is best known for her role as Laura Lee Winslow, the middle child of Carl and Harriette Winslow on the ABC/CBS television series "Family Matters" which ran
from 1989–1998.

 Her middle name is pronounced Sha-neen.
</item 5>

<item 6>
Tyler Perry's For Better or Worse
Tyler Perry's For Better or Worse is an American television sitcom created, written and executive produced by Tyler Perry.

 The series is based on and is a TV spin-off to Perry's 2007 film "Why Did I Get Married?

" and its 2010 sequel "Why Did I Get Married Too?

".

 The show premiered on TBS on November 25, 2011 and ended on July 22, 2017.

 Led by the comical, over-the-top antics of Marcus and Angela Williams, the ensemble follows three couples: Marcus and Angela, Joseph and Leslie, and Richard
and Keisha who are at various stages of their relationships as they go through the ups-and-downs of married life and dating.

 The third season of the series premiered on September 18, 2013, on the Oprah Winfrey Network.
</item 6>

<item 7>
Robert Oliveri
Robert Dane Oliveri (born April 28, 1978) is a former American actor.

 He is best known for his portrayal of Nick Szalinski in the 1989 Disney film, "Honey, I Shrunk the Kids", for which he was nominated for a Young Artist Award
and a Saturn Award.

 He reprised the role in the 1992 sequel, "Honey, I Blew Up the Kid" and the 3D film, "Honey, I Shrunk the Audience".

 He is also known as Kevin, Winona Ryder's little brother, in Tim Burton's "Edward Scissorhands".
</item 7>

<item 8>
Family Matters
Family Matters is an American sitcom which originated on ABC from September 22, 1989 to May 9, 1997, before moving to CBS from September 19, 1997 to July 17,
1998.

 A spin-off of "Perfect Strangers," the series revolves around the Winslow family, a middle-class African American family living in Chicago, Illinois.

 Midway through the first season, the show introduced the Winslows' nerdy neighbor Steve Urkel (Jaleel White), who quickly became its breakout character and
eventually the show's main character.

 Having run for nine seasons, "Family Matters" became the second longest-running non-animated US sitcom with a predominantly African American cast, behind only
"The Jeffersons" (11).

 Having aired 215 episodes, "Family Matters" is ranked third, behind only "Tyler Perry's House of Payne" (254), and "The Jeffersons" (253).
</item 8>

<item 9>
Darius McCrary
Darius Creston McCrary (born May 1, 1976) is an American film and television actor and singer.

 He is best known for his role as Edward "Eddie" Winslow, the oldest child of Carl and Harriette Winslow on the ABC/CBS television sitcom "Family Matters "which
ran from 1989–1998.

 Another one of McCrary's notable roles was as Scam in the 1987 comedy film "Big Shots", which was his film debut.

 He provided the voice of Jazz in the 2007 "Transformers" reboot.

 From December 2009 to October 2011, he portrayed photographer Malcolm Winters on the CBS daytime drama "The Young and the Restless".
</item 9>

<item 10>
Orlando Brown (actor)
Orlando Brown (born December 4, 1987) is an American actor, voice actor, rapper and singer.

 He is best known for his role as Eddie Thomas in "That's So Raven", 3J Winslow in "Family Matters", Tiger in "Major Payne", Max in "Two of a Kind", Damey Wayne
in the short-lived Waynehead, Dobbs in "Max Keeble's Big Move", and Frankie in "Eddie's Million Dollar Cook Off".
</item 10>

<item 11>
Townsend Coleman
Townsend Putnam Coleman III (born May 28, 1954) is an American voice actor who performed in many animated series and TV commercials beginning in the early
1980s.

 Among his most notable roles are Michaelangelo from "Teenage Mutant Ninja Turtles", Wayne Gretzky on "ProStars" and the title character in "Where's Waldo?

" and the eponymous "The Tick" and he also did additional voices in "Dexter's Laboratory", "The Powerpuff Girls", "Adventure Time", "Animaniacs", "The Buzz on
Maggie", "Camp Lazlo", "CatDog", "Catscratch", "Danny Phantom", "Dave the Barbarian", "", "The Fairly OddParents", "Foster's Home for Imaginary Friends",
"Gravity Falls", "Hi Hi Puffy AmiYumi", "", "The Loud House", "The Mighty B!

", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia
2000" (1999) and "Sing" (2016)
</item 11>

<item 12>
Jaimee Foxworth
Jaimee Monae Foxworth (born December 17, 1979) is an American actress and model.

 She is best known for her role of Judy Winslow, the youngest daughter of Carl and Harriette Winslow on the ABC/CBS sitcom "Family Matters".

 She later transitioned to pornographic films using the name Crave, starring in several titles.
</item 12>

<item 13>
Josh Charles
Joshua Aaron "Josh" Charles (born September 15, 1971) is an American stage, film and television actor.

 He is best known for the roles of Dan Rydell on "Sports Night;" Will Gardner on "The Good Wife", which earned him two Primetime Emmy Award nominations; and his
early work as Knox Overstreet in "Dead Poets Society".
</item 13>

<item 14>
Matthew Perry
Matthew Langford Perry (born August 19, 1969) is a Canadian-American actor, best known for his role as Chandler Bing on the long-running NBC television sitcom
"Friends", as well as his portrayal of Ron Clark in the 2006 television movie "The Ron Clark Story".
</item 14>

<item 15>
Michael Jai White
Michael Jai White (born November 10, 1967) is an American actor and martial artist who has appeared in numerous films and television series.

 He is the first African American to portray a major comic book superhero in a major motion picture, having starred as Al Simmons, the protagonist in the 1997
film "Spawn".

 White appeared as Marcus Williams in the Tyler Perry films "Why Did I Get Married?

" and "Why Did I Get Married Too?

", and starred as the character on the TBS/OWN comedy-drama television series "Tyler Perry's For Better or Worse".

 White portrayed Jax Briggs in "".

 White also portrayed boxer Mike Tyson in the 1995 HBO television movie "Tyson", and starred as Black Dynamite.
</item 15>

<item 16>
Dunston Checks In
Dunston Checks In is a 1996 American family comedy film starring Eric Lloyd, Graham Sack, Jason Alexander, Faye Dunaway, Rupert Everett, Paul Reubens, Glenn
Shadix, and introducing Sam the Orangutan as Dunston.

 It was written by John Hopkins and Bruce Graham and directed by Ken Kwapis.
</item 16>

<item 17>
Wingin' It
Wingin' It (originally titled Angel on Campus prior to its debut) is a Canadian teen sitcom which aired on Family.

 The series was produced by Temple Street Productions in association with Family.

 It stars Demetrius Joyette and Dylan Everett.

 This show included guest-stars from other Family Channel shows such as "The Latest Buzz".

 It was announced that the series was renewed for a third season on June 13, 2011.

 Family announced that the series is not planned for a fourth season.
</item 17>

<item 18>
Randy J. Goodwin
Randy J. Goodwin, born as Ivan Jerome Goodwin, is a Hollywood actor.

 He is perhaps best known for his role as "Kennedy Winslow" on "Fast Track" and "Max Ellis" on the show "Abby", as well as his recurring roles on "Girlfriends"
as "Davis Hamilton" and "The Vampire Diaries" as "Dr. Jonas Martin".
</item 18>

<item 19>
Lamman Rucker
Lamman Rucker (born October 6, 1971) is an American actor.

 Rucker began his career on the daytime soap operas "As the World Turns" and "All My Children", before roles in Tyler Perry's films "Why Did I Get Married?

", "Why Did I Get Married Too?

", and "Meet the Browns", and its television adaptation.

 In 2016, he began starring as Jacob Greenleaf in the Oprah Winfrey Network drama series, "Greenleaf".
</item 19>

<item 20>
In Living Color
In Living Color is an American sketch comedy television series that originally ran on Fox from April 15, 1990, to May 19, 1994.

 Brothers Keenen and Damon Wayans created, wrote and starred in the program.

 The show was produced by Ivory Way Productions in association with 20th Century Fox Television and was taped at stage 7 at the Fox Television Center on Sunset
Boulevard in Hollywood, California.

 The title of the series was inspired by the NBC announcement of broadcasts being presented "in living color" during the 1960s, prior to mainstream color
television.

 It also refers to the fact that most of the show's cast were black, unlike other sketch comedy shows such as "Saturday Night Live" whose casts are mostly
white.

 It was controversial due to the Wayans' decision to portray African-American humor from the ghetto in a time when mainstream American tastes regarding black
comedy had been set by more upscale shows such as "The Cosby Show", causing an eventual feud for control between Fox executives and the Wayans.
</item 20>
=== END ITEM id=829e1e40be84f65a ===
