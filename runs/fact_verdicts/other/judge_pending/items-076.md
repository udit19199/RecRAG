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

=== ITEM id=a2b6693a233c7b66 ===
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
229 - 234 Oxford , September 1990 . External links ( edit ) Vanishing point detection by three different proposed algorithms Vanishing point detection for
images and videos using open CV A tutorial covering many examples of linear perspective Trigonometric Calculation of Vanishing Points Brief explanation of the
rationale with an easy example Retrieved from `` https://en.wikipedia.org/w/index.php?title=Vanishing_point&oldid=833992453 '' Categories : Perspective
projection Geometry in computer vision Hidden categories : Use dmy dates from April 2013 Talk Views Contents About Wikipedia Asturianu Български Català Deutsch
Español فارسی Français 한국어 Italiano עברית Lëtzebuergesch Nederlands 日本 語 Norsk nynorsk Occitan Português Simple English Svenska Українська 中文 12 more Edit links
This page was last edited on 3 April 2018 , at 11 : 11 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may
apply . By using this site , you agree to the Terms of Use and Privacy Policy .
</item 1>

<item 2>
Drawing
A similar effect can be achieved by drawing different tones close together . A light edge next to a dark background stands out to the eye , and almost appears
to float above the surface . Form and Proportion ( edit ) Proportions of the human body Measuring the dimensions of a subject while blocking in the drawing is
an important step in producing a realistic rendition of the subject . Tools such as a compass can be used to measure the angles of different sides . These
angles can be reproduced on the drawing surface and then rechecked to make sure they are accurate . Another form of measurement is to compare the relative sizes
of different parts of the subject with each other . A finger placed at a point along the drawing implement can be used to compare that dimension with other
parts of the image . A ruler can be used both as a straightedge and a device to compute proportions . Variation of proportion with age When attempting to draw a
complicated shape such as a human figure , it is helpful at first to represent the form with a set of primitive volumes . Almost any form can be represented by
some combination of the cube , sphere , cylinder , and cone .
</item 2>

<item 3>
Vanishing point
She notes , in terms of projective geometry , the vanishing point is the image of the point at infinity associated with L , as the sightline from O through the
vanishing point is parallel to L . Vanishing line ( edit ) As a vanishing point originates in a line , so a vanishing line originates in a plane α that is not
parallel to the picture π . Given the eye point O , and β the plane parallel to α and lying on O , then the vanishing line of α is β ∩ π . For example , when α
is the ground plane and β is the horizon plane , then the vanishing line of α is the horizon line β ∩ π . Anderson notes , `` Only one particular vanishing line
occurs , often referred to as the `` horizon '' . To put it simply , the vanishing line of some plane , say α , is obtained by the intersection of the image
plane with another plane , say β , parallel to the plane of interest ( α ) , passing through the camera center . For different sets of lines parallel to this
plane α , their respective vanishing points will lie on this vanishing line .
</item 3>

<item 4>
Vanishing point
Single point perspective projection . Double point perspective projection . Pietro Perugino 's use of perspective in the Delivery of the Keys fresco at the
Sistine Chapel ( 1481 -- 82 ) helped bring the Renaissance to Rome . Detection of vanishing points ( edit ) Several methods for vanishing point detection make
use of the line segments detected in images . Other techniques involve considering the intensity gradients of the image pixels directly . There are
significantly large numbers of vanishing points present in an image . Therefore , the aim is to detect the vanishing points that correspond to the principal
directions of a scene . This is generally achieved in two steps . The first step , called the accumulation step , as the name suggests , clusters the line
segments with the assumption that a cluster will share a common vanishing point . The next step finds the principal clusters present in the scene and therefore
it is called the search step . In the accumulation step , the image is mapped onto a bounded space called the accumulator space . The accumulator space is
partitioned into units called cells . Barnard assumed this space to be a Gaussian sphere centered on the optical center of the camera as an accumulator space .
</item 4>

<item 5>
Vanishing point
A , B , C , D and V are points on the image , their separation given in pixels ; A ' , B ' , C ' and D ' are in the real world , their separation in metres . In
( 1 ) , the width of the side street , W is computed from the known widths of the adjacent shops . In ( 2 ) , the width of only one shop is needed because a
vanishing point , V is visible . Camera calibration : The vanishing points of an image contain important information for camera calibration . Various
calibration techniques have been introduced using the properties of vanishing points to find intrinsic and extrinsic calibration parameters . 3D reconstruction
: A man - made environment has two main characteristics -- several lines in the scene are parallel , and a number of edges present are orthogonal . Vanishing
points aid in comprehending the environment . Using sets of parallel lines in the plane , the orientation of the plane can be calculated using vanishing points
. Torre and Coelho performed extensive investigation in the use of vanishing points to implement a full system .
</item 5>

<item 6>
Vanishing point
Vanishing point - wikipedia Vanishing point Jump to : navigation , search For other uses , see Vanishing point ( disambiguation ) . A vanishing point can be
seen at the far end of this railroad . A vanishing point is a point on the image plane of a perspective drawing where the two - dimensional perspective
projections ( or drawings ) of mutually parallel lines in three - dimensional space appear to converge . When the set of parallel lines is perpendicular to a
picture plane , the construction is known as one - point perspective , and their vanishing point corresponds to the oculus , or `` eye point '' , from which the
image should be viewed for correct perspective geometry . Traditional linear drawings use objects with one to three sets of parallels , defining one to three
vanishing points . Part of a series on Graphical projection Planar ( show ) Parallel projection Orthographic projection Multiview projection Axonometric
projection Isometric projection Oblique projection Perspective projection Curvilinear perspective Reverse perspective Views ( show ) 2.
</item 6>

<item 7>
Drawing
Once these basic volumes have been assembled into a likeness , then the drawing can be refined into a more accurate and polished form . The lines of the
primitive volumes are removed and replaced by the final likeness . Drawing the underlying construction is a fundamental skill for representational art , and is
taught in many books and schools . Its correct application resolves most uncertainties about smaller details , and makes the final image look consistent . A
more refined art of figure drawing relies upon the artist possessing a deep understanding of anatomy and the human proportions . A trained artist is familiar
with the skeleton structure , joint location , muscle placement , tendon movement , and how the different parts work together during movement . This allows the
artist to render more natural poses that do not appear artificially stiff . The artist is also familiar with how the proportions vary depending on the age of
the subject , particularly when drawing a portrait . Two - point perspective drawing Perspective ( edit ) Linear perspective is a method of portraying objects
on a flat surface so that the dimensions shrink with distance . Each set of parallel , straight edges of any object , whether a building or a table , follows
lines that eventually converge at a vanishing point .
</item 7>

<item 8>
Vanishing point
This is one - point perspective . Similarly , when the image plane intersects two world - coordinate axes , lines parallel to those planes will meet at infinity
and form two vanishing points . This is called two - point perspective . In three - point perspective the image plane intersects the x , y , and z axes and
therefore lines parallel to these axes intersect , resulting in three different vanishing points . See also : Property 1 below Theorem ( edit ) The vanishing
point theorem is the principal theorem in the science of perspective . It says that the image in a picture plane π of a line L in space , not parallel to the
picture , is determined by its intersection with π and its vanishing point . Some authors have used the phrase , `` the image of a line includes its vanishing
point '' . Guidobaldo del Monte gave several verifications , and Humphry Ditton called the result the `` main and Great Proposition '' . Brook Taylor wrote the
first book in English on perspective in 1714 , which introduced the term `` vanishing point '' and was the first to fully explain the geometry of multipoint
perspective , and historian Kirsti Andersen compiled these observations .
</item 8>

<item 9>
Vanishing point
Using perspective pinhole projections , a point on L projected on the image plane will have coordinates defined as , x ′ = f x / z = f d − bz / az y ′ = f y / z
= f c / z This is the parametric representation of the image L ′ of the line L with z as the parameter . When z → − ∞ it stops at the point ( x ′ , y ′ ) = ( −
fb / a , 0 ) on the x ′ axis of the image plane . This is the vanishing point corresponding to all parallel lines with slope − b / a in the plane π . All
vanishing points associated with different lines with different slopes belonging to plane π will lie on the x ′ axis , which in this case is the horizon line .
2 . Let A , B , and C be three mutually orthogonal straight lines in space and v ≡ ( x , y , f ) , v ≡ ( x , y , f ) , v ≡ ( x , y , f ) be the three
corresponding vanishing points respectively .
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
Vanishing point
With the assumption that the environment consists of objects with only parallel or perpendicular sides , also called Lego - land , using vanishing points
constructed in a single image of the scene they recovered the 3D geometry of the scene . Similar ideas are also used in the field of robotics , mainly in
navigation and autonomous vehicles , and in areas concerned with object detection . See also ( edit ) Graphical projection References ( edit ) ^ Jump up to :
Kirsti Andersen ( 2007 ) Geometry of an Art , p. xxx , Springer , ISBN 0 - 387 - 25961 - 9 ^ Jump up to : B. Caprile , V. Torre ( 1 ) `` Using Vanishing Points
for Camera Calibration '' , International Journal of Computer Vision , Volume 4 , Issue 2 , pp. 127 - 139 , March 1990 Jump up ^ H. Ditton ( 1712 ) Treatise on
Perspective , p 45 Jump up ^ S.T. Barnard ' Interpreting Perspective Images `` , Artificial Intelligence 21 , 1983 , pp.
</item 11>

<item 12>
Drawing
Typically this convergence point is somewhere along the horizon , as buildings are built level with the flat surface . When multiple structures are aligned with
each other , such as buildings along a street , the horizontal tops and bottoms of the structures typically converge at a vanishing point . When both the fronts
and sides of a building are drawn , then the parallel lines forming a side converge at a second point along the horizon ( which may be off the drawing paper . )
This is a two - point perspective . Converging the vertical lines to a third point above or below the horizon then produces a three - point perspective . Depth
can also be portrayed by several techniques in addition to the perspective approach above . Objects of similar size should appear ever smaller the further they
are from the viewer . Thus the back wheel of a cart appears slightly smaller than the front wheel . Depth can be portrayed through the use of texture . As the
texture of an object gets further away it becomes more compressed and busy , taking on an entirely different character than if it was close . Depth can also be
portrayed by reducing the contrast in more distant objects , and by making their colors less saturated .
</item 12>

<item 13>
Vanishing point
A line segment on the image corresponds to a great circle on this sphere , and the vanishing point in the image is mapped to a point . The Gaussian sphere has
accumulator cells that increase when a great circle passes through them , i.e. in the image a line segment intersects the vanishing point . Several
modifications have been made since , but one of the most efficient techniques was using the Hough Transform , mapping the parameters of the line segment to the
bounded space . Cascaded Hough Transforms have been applied for multiple vanishing points . The process of mapping from the image to the bounded spaces causes
the loss of the actual distances between line segments and points . In the search step , the accumulator cell with the maximum number of line segments passing
through it is found . This is followed by removal of those line segments , and the search step is repeated until this count goes below a certain threshold . As
more computing power is now available , points corresponding to two or three mutually orthogonal directions can be found . Applications of vanishing points (
edit ) Use of cross-ratios in projective geometry to measure real - world dimensions of features depicted in a perspective projection .
</item 13>

<item 14>
Objects in mirror are closer than they appear
Iranian film Objects in Mirror ( fa ) See also ( edit ) Blind spot ( automobile ) Blind spot monitor Driver visibility Parking sensors Rear - view mirror Mind
the gap , another safety warning used at various London Underground stations that has also become a well - known catchphrase . References ( edit ) Jump up ^ For
example , in the U.S , PART 571 Federal Motor Vehicle Safety Standards , Section 571.111 S5. 4.2 `` Each convex mirror shall have permanently and indelibly
marked at the lower edge of the mirror 's reflective surface , in letters not less than 4.8 mm nor more than 6.4 mm high the words `` Objects in Mirror Are
Closer Than They Appear . '' Jump up ^ Why does the passenger side window on my car state ' objects in mirror are closer than they appear ? ' Explanation from
PhysLink.com .
</item 14>

<item 15>
Vanishing point
435 - 462 Jump up ^ D. Liebowitz and A. Zisserman `` Metric Rectification for perspective images of planes '' , IEEE Conf . Computer Vision and Pattern
Recognition , June 1998 , Santa Barbara , CA , pp. 482 - 488 Jump up ^ R.T. Collins , and R. Weiss `` Vanishing Point Calculation as a Statistical Inference on
the Unit Sphere '' Proceedings of ICCV3 , December , 1990 Jump up ^ C. Coelho , M. Straforani , M. Campani `` Using Geometrical Rules and a priori Knowledge for
the Understanding of Indoor Scenes '' Proceedings BMVC90 , p. 229 - 234 Oxford , September 1990 .
</item 15>

<item 16>
Optic chiasm
The optic chiasm is located at the bottom of the brain immediately below the hypothalamus . The optic chiasm is found in all vertebrates , although in
cyclostomes ( lampreys and hagfishes ) it is located within the brain . Contents ( hide ) 1 Structure 2 Other animals 3 Additional images 4 History 5 See also 6
References 7 External links Structure ( edit ) The optic nerve fibres on the nasal sides of each retina cross over ( decussate ) to the opposite side of the
brain via the optic nerve at the optic chiasm ( decussation of medial fibers ) . The temporal hemiretina , on the other hand , stays on the same side . The
inferonasal retina are related to anterior portion of the optic chiasm whereas superonasal retinal fibers are related to the posterior portion of the optic
chiasm . The crossing over of optic nerve fibres at the optic chiasm allows the visual cortex to receive the same hemispheric visual field from both eyes .
Superimposing and processing these monocular visual signals allow the visual cortex to generate binocular and stereoscopic vision .
</item 16>

<item 17>
Vanishing point
If we know the coordinates of one of these points , say v , and the direction of a straight line on the image plane , which passes through a second point , say
v , we can compute the coordinates of both v and v 3 . Let A , B , and C be three mutually orthogonal straight lines in space and v ≡ ( x , y , f ) , v ≡ ( x ,
y , f ) , v ≡ ( x , y , f ) be the three corresponding vanishing points respectively . The orthocenter of the triangle with vertices in the three vanishing
points is the intersection of the optical axis and the image plane . Curvilinear and reverse perspective ( edit ) A curvilinear perspective is a drawing with
either 4 or 5 vanishing points . In 5 - point perspective the vanishing points are mapped into a circle with 4 vanishing points at the cardinal headings N , W ,
S , E and one at the circle 's origin . A reverse perspective is a drawing with vanishing points that are placed outside the painting with the illusion that
they are `` in front of '' the painting . Single point perspective projection . Double point perspective projection .
</item 17>

<item 18>
Thunderstorm
In the early 20th century , the term was used as a synonym for cold front . The squall line contains heavy precipitation , hail , frequent lightning , strong
straight line winds , and possibly tornadoes and waterspouts . Severe weather in the form of strong straight - line winds can be expected in areas where the
squall line itself is in the shape of a bow echo , within the portion of the line that bows out the most . Tornadoes can be found along waves within a line echo
wave pattern , or LEWP , where mesoscale low pressure areas are present . Some bow echoes in the summer are called derechos , and move quite fast through large
sections of territory . On the back edge of the rain shield associated with mature squall lines , a wake low can form , which is a mesoscale low pressure area
that forms behind the mesoscale high pressure system normally present under the rain canopy , which are sometimes associated with a heat burst .
</item 18>

<item 19>
Vanishing point
5 D Bird 's - eye view Cross section Cutaway drawing Exploded view drawing Fisheye lens Panorama Worm 's - eye view Zoom lens Topics ( show ) 3D projection
Anamorphosis Axonometry Computer graphics Computer - aided design Descriptive geometry Engineering drawing Map projection Picture plane Plans ( drawings )
Projection ( linear algebra ) Projection plane Projective geometry Stereoscopy Technical drawing Vanishing point Video game graphics Viewing frustum Contents (
hide ) 1 Vector notation 2 Theorem 3 Vanishing line 4 Properties of vanishing points 5 Curvilinear and reverse perspective 6 Detection of vanishing points 7
Applications of vanishing points 8 See also 9 References 10 External links Vector notation ( edit ) A 2D construction of perspective viewing , showing the
formation of a vanishing point The vanishing point may also be referred to as the `` direction point '' , as lines having the same directional vector , say D ,
will have the same vanishing point or converge at the same vanishing points .
</item 19>

<item 20>
Vanishing point
The horizon line is a theoretical line that represents the eye level of the observer . If the object is below the horizon line , its vanishing lines angle up to
the horizon line . If the object is above , they slope down . All vanishing lines end at the horizon line . Properties of vanishing points ( edit ) 1 .
Projections of two sets of parallel lines lying in some plane π appear to converge , i.e. the vanishing point associated with that pair , on a horizon line , or
vanishing line H formed by the intersection of the image plane with the plane parallel to π and passing through the pinhole . Proof : Consider the ground plane
π , as y = c which is , for the sake of simplicity , orthogonal to the image plane . Also , consider a line L that lies in the plane π , which is defined by the
equation ax + bz = d .
</item 20>
=== END ITEM id=a2b6693a233c7b66 ===

=== ITEM id=9a9097d99d3a3e53 ===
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
Super Bowl XXXIX
Head coach : Bill Belichick Coaches : Romeo Crennel Brian Daboll Jeff Davidson Ivan Fears Pepper Johnson Josh McDaniels Eric Mangini Matt Patricia Markus Paul
Dean Pees Dante Scarnecchia Brad Seely Cory Undlin Charlie Weis Mike Woicik New England Patriots Founded in 1960 Formerly the Boston Patriots ( 1960 -- 70 )
Based and headquartered in Foxborough , Massachusetts Franchise Franchise History Hall of Fame Patriot Place Seasons Players Coaches First - round draft picks
Starting quarterbacks Strategy Broadcasters Stadiums Nickerson Field Fenway Park Alumni Stadium Harvard Stadium Foxboro Stadium Gillette Stadium Culture Billy
Sullivan Robert Kraft Jonathan Kraft Pat Patriot Cheerleaders `` I 'm Shipping Up to Boston '' `` Crazy Train '' `` Your Love '' Patriot Reign Family Guy ``
Patriot Games '' `` 3 Acts of God '' `` Gronkowsbees '' `` Stunning and Brave '' ( South Park episode ) Lore Snowplow Game St. Louis Stallions Tuck Rule Game 16
- 0 Spygate 2007 game vs. New York Giants Helmet Catch Butt fumble Deflategate 28 -- 3 Philly Special Rivalries Buffalo Bills Miami Dolphins New York Jets
Baltimore Ravens Denver Broncos Indianapolis
</item 1>

<item 2>
Philadelphia Eagles
Foles had his best game since week 15 and threw for 352 passing yards and 3 touchdowns including an impressive flea flicker touchdown pass . This win marked the
franchise 's third Super Bowl appearance and a berth in Super Bowl LII for a 2005 rematch against Tom Brady and the New England Patriots . With Foles at the
helm , the Eagles started off the game strong , leading the Patriots 22 -- 12 at halftime . In the second half the Patriots gained momentum and for the first
time took the lead in the 4th quarter 33 -- 32 . The Eagles rallied back and scored an 11 - yard Touchdown to tight end Zach Ertz . Later the Eagles converted
on a 46 - yard field goal by Jake Elliott to lead 41 -- 33 . On the final play of the game with 9 seconds left , Brady threw a hail - mary pass directed toward
tight end Rob Gronkowski which was bobbled by Patrick Robinson before being dropped in the end - zone as time expired , securing the win for the Eagles 41 -- 33
, and ending the 58 - year long championship drought .
</item 2>

<item 3>
Super Bowl XXXIX
The Patriots , who entered the Super Bowl after compiling a 14 -- 2 regular season record , became the first team since the 1997 -- 1998 Denver Broncos to win
consecutive Super Bowls . New England also became the second team after the Dallas Cowboys to win three Super Bowls in four years . The Eagles were making their
second Super Bowl appearance after posting a 13 -- 3 regular season record . The game was close throughout , with the teams battling to a 14 -- 14 tie by the
end of the third quarter . The Patriots then scored 10 points in the 4th quarter with Corey Dillon 's 2 - yard touchdown run and Adam Vinatieri 's 22 - yard
field goal . The Eagles then cut their deficit to 24 -- 21 , with quarterback Donovan McNabb 's 30 - yard touchdown pass to receiver Greg Lewis , with 1 : 48
remaining in the game but could not sustain the comeback . Overall , New England forced four turnovers , while Patriots wide receiver Deion Branch was named
Super Bowl MVP for recording 133 receiving yards and tied the Super Bowl record with 11 catches .
</item 3>

<item 4>
Super Bowl XXXIX
For the Eagles , with the loss , the city of Philadelphia would not see its first championship since the 76ers swept the 1983 NBA Finals until the next time
their city 's teams played for a championship , when the Phillies won the 2008 World Series . The Eagles did not return to the Super Bowl until 2017 , also with
a 13 - 3 record , and defeating the Falcons and Vikings in the playoffs . The Eagles and the Patriots met again in Super Bowl LII , following the 2017 season ,
with the Eagles taking their revenge 41 -- 33 . This is the last time that a team has won back - to - back Super Bowls , with the Patriots losing their second
playoff game a year later and then , for the next eight years , every team either losing their first playoff game or missing them altogether . The streak was
broken in 2014 when the Seahawks defeated the Panthers and ultimately advanced to the Super Bowl , only to lose to a Patriots goal line stand .
</item 4>

<item 5>
Super Bowl XXXIX
Super Bowl XXXIX - wikipedia Super Bowl XXXIX Jump to : navigation , search Super Bowl XXXIX New England Patriots ( AFC ) Philadelphia Eagles ( NFC ) 24 21
Total NE 0 7 7 10 24 PHI 0 7 7 7 21 Date February 6 , 2005 ( 2005 - 02 - 06 ) Stadium Alltel Stadium , Jacksonville , Florida MVP Deion Branch , Wide Receiver
Favorite Patriots by 7 Referee Terry McAulay Attendance 78,125 Future Hall of Famers Patriots : None Eagles : Brian Dawkins , Terrell Owens Ceremonies National
anthem The combined choirs of the U.S. Military Academy , the U.S. Naval Academy , the U.S. Air Force Academy , and the U.S. Coast Guard Academy , and U.S. Army
Herald Trumpets .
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
Philadelphia Eagles
Philadelphia Eagles . September 9 , 2016 . Retrieved September 17 , 2017 . Jump up ^ `` Philadelphia Eagles Team Capsule '' ( PDF ) . 2017 Official National
Football League Record and Fact Book . National Football League . August 22 , 2017 . Retrieved September 17 , 2017 . Jump up ^ `` Top 10 NFL Rivalries Of All
Time : No. 4 Giants - Eagles '' . Sports Illustrated . December 15 , 2005 . Retrieved September 17 , 2017 . Jump up ^ Chadiha , Jeffri ( October 31 , 2007 ) .
`` Ranking the NFL 's best rivalries : Where does Colts - Pats fit ? '' . ESPN.com . Retrieved April 12 , 2008 . Jump up ^ Bryan , Dave ( September 20 , 2016 )
. `` After 8 Straight Losses , Steelers Looking For Philadelphia Freedom Sunday Against Eagles '' . SteelersDepot.com . Retrieved September 17 , 2017 .
</item 7>

<item 8>
Super Bowl XXXIX
It was the first time New England trailed during the entire postseason . On their ensuing drive , the Patriots moved the ball to the Eagles four - yard line ,
mainly on plays by running back Corey Dillon , who caught two screen passes for 29 yards and rushed for 25 . But quarterback Tom Brady fumbled the ball on a
fake handoff Play - action pass and Philadelphia defender Darwin Walker recovered it . However , the Eagles could not take advantage of the turnover and had to
punt after 3 plays . Eagles punter Dirk Johnson 's punt went just 29 yards , giving the Patriots the ball at Philadelphia 's 37 - yard line . The Patriots then
drove 37 yards to score on Brady 's 4 - yard pass to receiver David Givens with 1 : 10 remaining in the period , tying the game 7 -- 7 by halftime . It was only
the second halftime tie in Super Bowl history and the first time both of the game 's first two quarters ended tied .
</item 8>

<item 9>
Philadelphia Eagles
Although McNabb threw 3 touchdown passes and 357 yards in the game , and the score was tied 14 -- 14 going into the fourth quarter , the Patriots outscored the
Eagles and scored ten straight points . McNabb completed a 30 - yard touchdown pass , and the Eagles defense held the Patriots to a 3 and out , but a crucial
interception with 46 seconds left on the clock secured their fate . 2005 - 2012 Brian Dawkins was one of the premier safeties in the NFL , and earned him the
role of Eagles ' defensive captain , and a mainstay on the Eagles . The team took a step back in 2005 with a 6 -- 10 record . McNabb had played with a sports
hernia and a broken thumb , starting 4 -- 2 but losing three in a row , before McNabb finally succumbs to injury and is out for the rest of the season . For
obnoxious behavior and a feud with McNabb , Owens was suspended after 7 games , eventually being cut .
</item 9>

<item 10>
Super Bowl XXXIX
The Eagles failed to recover their ensuing onside kick attempt , with Christian Fauria catching the ball cleanly and sliding down to seal possession for New
England . The Patriots then played it safe by running the ball 3 times and forcing Philadelphia to use all of its timeouts . New England punter Josh Miller then
pinned the Eagles back at their own 4 - yard line with just 46 seconds left in the game . Philadelphia then tried one last desperate drive to win or tie the
game . But on first down , McNabb was pressured into making a rushed pass to Westbrook at the line of scrimmage . Instead of dropping the pass to stop the clock
, Westbrook made the mistake of catching the ball and was immediately tackled for no gain , keeping the clock running and forcing the Eagles to run back to the
line of scrimmage for their next play with no huddle . On second down , McNabb threw an incomplete pass intended for Owens . Finally on third down , McNabb
threw a pass that deflected off of the outstretched fingertips of Smith and into the arms of Harrison for an interception with nine seconds left .
</item 10>
=== END ITEM id=9a9097d99d3a3e53 ===

=== ITEM id=7a9325a6677ef2c3 ===
Gold sentences and facts:
Sentence 0: The Nightmare Before Christmas originated in a poem written by Tim Burton in 1982 , while he was working as an animator at Walt Disney Feature Animation . With the success of Vincent in the same year , Walt Disney Studios began to consider developing The Nightmare Before Christmas as either a short film or 30 - minute television special . Over the years , Burton 's thoughts regularly returned to the project , and in 1990 , he made a development deal with Disney . Production started in July 1991 in San Francisco ; Disney released the film through its Touchstone Pictures banner because the studio believed the film would be `` too dark and scary for kids '' .
  Fact 0.0: The Nightmare Before Christmas originated in a poem written by Tim Burton in 1982.
  Fact 0.1: Tim Burton wrote the poem in 1982 while he was working as an animator at Walt Disney Feature Animation.
  Fact 0.2: Walt Disney Studios began to consider developing The Nightmare Before Christmas in the same year as the success of Vincent.
  Fact 0.3: Walt Disney Studios considered developing The Nightmare Before Christmas as either a short film or a 30-minute television special.
  Fact 0.4: Tim Burton's thoughts regularly returned to The Nightmare Before Christmas over the years.
  Fact 0.5: Tim Burton made a development deal with Disney in 1990.
  Fact 0.6: Production of The Nightmare Before Christmas started in July 1991 in San Francisco.
  Fact 0.7: Disney released The Nightmare Before Christmas through its Touchstone Pictures banner.
  Fact 0.8: Disney released the film through Touchstone because the studio believed the film would be 'too dark and scary for kids'.

Retrieved items:
<item 1>
*The Nightmare Before Christmas* was a critical and financial success, earning over $76 million in its initial run and becoming the first animated film
nominated for the Academy Award for Best Visual Effects. Disney reissued it annually in Disney Digital 3-D from 2006 to 2009, making it the first stop-motion
feature fully converted to 3-D. Its fantasy setting, Halloween Town, is populated by monsters, ghosts, ghouls, goblins, zombies, vampires, werewolves
</item 1>

<item 2>
The Nightmare Before Christmas
The Nightmare Before Christmas - wikipedia The Nightmare Before Christmas Jump to : navigation , search This article is about the film . For other uses , see
The Nightmare Before Christmas ( disambiguation ) . The Nightmare Before Christmas Theatrical release poster Directed by Henry Selick Produced by Tim Burton
Denise Di Novi Screenplay by Caroline Thompson Story by Michael McDowell ( adaptation ) Based on Story and characters by Tim Burton Starring Chris Sarandon
Danny Elfman Catherine O'Hara William Hickey Glenn Shadix Paul Reubens Ken Page Ed Ivory Music by Danny Elfman Cinematography Pete Kozachik Edited by Stan Webb
Production companies Touchstone Pictures Skellington Productions Distributed by Buena Vista Pictures Release date October 29 , 1993 ( 1993 - 10 - 29 ) Running
time 76 minutes Country United States Language English Budget $18 million Box office $76.2 million The Nightmare Before Christmas ( also known as Tim Burton 's
The Nightmare Before Christmas ) is a 1993 American stop - motion animated musical dark fantasy film directed by Henry Selick , and produced and conceived by
Tim Burton .
</item 2>

<item 3>
The Nightmare Before Christmas
Nightmare marked Burton 's third film in a row to have a Christmas setting . Burton could not direct because of his commitment to Batman Returns and he did not
want to be involved with `` the painstakingly slow process of stop motion '' . To adapt his poem into a screenplay , Burton approached Michael McDowell , his
collaborator on Beetlejuice . McDowell and Burton experienced creative differences , which convinced Burton to make the film as a musical with lyrics and
compositions by frequent collaborator Danny Elfman . Elfman and Burton created a rough storyline and two - thirds of the film 's songs . Elfman found writing
Nightmare 's eleven songs as `` one of the easiest jobs I 've ever had . I had a lot in common with Jack Skellington . '' Caroline Thompson still had yet to be
hired to write the screenplay . With Thompson 's screenplay , Selick stated , `` there are very few lines of dialogue that are Caroline 's . She became busy on
other films and we were constantly rewriting , re-configuring and developing the film visually . ''
</item 3>

<item 4>
The Nightmare Before Christmas
He created concept art and storyboards for the project in collaboration with Rick Heinrichs , who also sculpted character models ; Burton later showed his and
Heinrichs ' works - in - progress to Henry Selick , also a Disney animator at the time . After the success of Vincent in 1982 , Disney started to consider
developing The Nightmare Before Christmas as either a short film or 30 - minute holiday television special . However , the project 's development eventually
stalled , as its tone seemed `` too weird '' to the company . As Disney was unable to `` offer his nocturnal loners enough scope '' , Burton was fired from the
studio in 1984 , and went on to direct the commercially successful films Beetlejuice and Batman . Director Henry Selick ( left ) and producer Tim Burton ( right
) on the Nightmare Before Christmas set . Over the years , Burton regularly thought about the project . In 1990 , Burton found out that Disney still owned the
film rights . He and Selick committed to produce a full - length film with the latter as director . Disney was looking forward to Nightmare `` to show
capabilities of technical and storytelling achievements that were present in Who Framed Roger Rabbit . ''
</item 4>

<item 5>
The Nightmare Before Christmas
Nightmare Before Christmas Behind The Scenes A time lapse of the stop - motion animation process . Tim Burton 's The Nightmare Before Christmas Characters (
Jack Skellington ) Film The Nightmare Before Christmas Video games Oogie 's Revenge The Pumpkin King Kingdom Hearts Music The Nightmare Before Christmas
Nightmare Revisited `` This Is Halloween '' Attraction Haunted Mansion Holiday Portal Films directed by Henry Selick The Nightmare Before Christmas ( 1993 )
James and the Giant Peach ( 1996 ) Monkeybone ( 2001 ) Moongirl ( 2005 ) Coraline ( 2009 ) The Shadow King ( TBA ) Tim Burton Filmography Frequent collaborators
Unproduced projects Tim Burton Productions Directorial works Feature films Pee - wee 's Big Adventure ( 1985 ) Beetlejuice ( 1988 ) Batman ( 1989 ) Edward
Scissorhands ( 1990 ) Batman Returns ( 1992 ) Ed Wood ( 1994 ) Mars Attacks ! ( 1996 ) Sleepy Hollow ( 1999 ) Planet of the Apes ( 2001 ) Big Fish ( 2003 )
Charlie and the Chocolate Factory ( 2005 ) Corpse Bride ( 2005 ) Sweeney Todd : The
</item 5>

<item 6>
The Nightmare Before Christmas
The film was met with both critical and financial success , grossing over $76 million during its initial run . It was nominated for the Academy Award for Best
Visual Effects , a first for an animated film . The film has since been reissued by Walt Disney Pictures , and was re-released annually in Disney Digital 3 - D
from 2006 until 2009 , making it the first stop - motion animated feature to be entirely converted to 3D . Contents ( hide ) 1 Plot 2 Voice cast 3 Production
3.1 Development 3.2 Filming 4 Soundtracks 5 Release 5.1 Home media 5.2 Marketing 6 Reception 6.1 Box office 6.2 Critical response 6.3 Accolades 7 Possible
sequel 8 Related media 9 See also 10 Notes 11 References 12 Further reading 13 External links Plot ( edit ) Halloween Town is a fantasy world filled with
citizens such as deformed monsters , ghosts , ghouls , goblins , zombies , mummies , vampires , werewolves , and witches .
</item 6>

<item 7>
Disney re-released *The Nightmare Before Christmas* in 3-D on October 20, 2006, with Industrial Light & Magic assisting; it returned annually in 2007 and 2008.
Since 2010, Hollywood’s El Capitan Theatre has screened it in 4-D each October through Halloween. Home releases began on VHS in 1994 and DVD in 1997. A 2000
special-edition DVD added commentary, a making-of documentary, artwork,
</item 7>

<item 8>
The Nightmare Before Christmas
Other songs included are original holiday songs changed to incorporate the theme of the movie . The last song on the list , however , is the soundtrack for the
Disneyland Haunted Mansion Holiday ride . Release ( edit ) Disney decided to release the film under their Touchstone Pictures banner because they thought the
film would be `` too dark and scary for kids '' , Selick remembered . `` Their biggest fear , and why it was kind of a stepchild project , ( was ) they were
afraid of their core audience hating the film and not coming . '' To convey Burton 's involvement and attract a wider audience , Disney marketed the film as Tim
Burton 's The Nightmare Before Christmas . Burton explained that , `` ... it turned more into more of a brand - name thing , it turned into something else ,
which I 'm not quite sure about . '' The film premiered at the New York Film Festival on October 9 , and was given a limited release on October 15 , 1993 ,
before its wide theatrical release on October 29 .
</item 8>

<item 9>
*The Nightmare Before Christmas* follows Jack Skellington of Halloween Town, who discovers Christmas Town and attempts to celebrate Christmas with comic,
sinister results. Tim Burton conceived it as a poem in 1982; production began in 1991, with Henry Selick directing while Burton was busy with *Batman Returns*.
Danny Elfman composed the songs and score and sang Jack; the voice cast includes Chris Sarandon, Catherine O’Hara, and Ken Page. Released by Disney’s Touchstone
label
</item 9>

<item 10>
The Nightmare Before Christmas
E. Disney Walt Disney Don Hahn Jeffrey Katzenberg John Lasseter Peter Schneider Thomas Schumacher David Stainton Disney 's Nine Old Men Les Clark Marc Davis
Ollie Johnston Milt Kahl Ward Kimball Eric Larson John Lounsbery Wolfgang Reitherman Frank Thomas Related topics History Disney animators ' strike Disney
Renaissance Methods and technologies 12 basic principles of animation Computer Animation Production System Disney Animation : The Illusion of Life Multiplane
camera Documentaries Frank and Ollie ( 1995 ) The Sweatbox ( 2001 ) Dream On Silly Dreamer ( 2005 ) Waking Sleeping Beauty ( 2009 ) Other Disney animation units
Disney Television Animation DisneyToon Studios ( WDAS unit ) Lucasfilm Animation Marvel Animation Pixar Animation Studios Circle 7 ( defunct ) Miscellaneous
Alice Comedies Laugh - O - Gram Studio List of Disney animated shorts List of Disney theatrical animated features unproduced Oswald the Lucky Rabbit Mickey
Mouse ( film series ) Silly Symphonies Once Upon a Time Saturn Award for Best Fantasy Film The Golden Voyage of Sinbad ( 1973 ) Doc Savage : The Man of Bronze (
1974 / 75 ) The Holes ( 1976 ) Oh ,
</item 10>

<item 11>
The Nightmare Before Christmas
The Nightmare Before Christmas was reissued by Disney under the Walt Disney Pictures banner and re-released on October 20 , 2006 , with conversion to Disney
Digital 3 - D. Industrial Light & Magic assisted in the process . The film subsequently received annually releases in October 2007 and 2008 . The El Capitan
Theatre in Hollywood , California has been showing the film in 4 - D screenings annually in October , ending on Halloween , since 2010 . The reissues have led
to a reemergence of 3 - D films and advances in RealD Cinema . Home media ( edit ) With years of successful home video sales , Nightmare subsequently achieved
the ranks of a cult film . Touchstone Home Video first released the film on VHS on September 30 , 1994 , and on DVD on December 2 , 1997 . The DVD release
contained no special features . Nightmare was released a second time on October 3 , 2000 as a special edition .
</item 11>

<item 12>
The Nightmare Before Christmas
The release included an audio commentary by Selick and cinematographer Pete Kozachik , a 28 - minute making - of documentary , a gallery of concept art ,
storyboards , test footage and deleted scenes . Burton 's Vincent and Frankenweenie were also included . Both DVDs were non-anamorphic widescreen releases .
Walt Disney Studios Home Entertainment released the film on DVD again ( this time with an anamorphic transfer ) and on Blu - ray Disc ( for the first time ) on
August 26 , 2008 as a two - disc digitally remastered `` collector 's edition '' , but still containing the same special features . Walt Disney Studios Home
Entertainment released The Nightmare Before Christmas on Blu - ray 3D on August 30 , 2011 . The release included a Blu - ray 3D disc , Blu - ray Disc and a DVD
that includes both a DVD and digital copy of the film . Marketing ( edit ) Disney has undertaken an extensive marketing campaign of these characters across many
media . Since 2001 , Disneyland has held a seasonal Nightmare Before Christmas theme for its Haunted Mansion Holiday attraction .
</item 12>

<item 13>
*The Nightmare Before Christmas* (1993) is a stop-motion musical dark fantasy conceived and produced by Tim Burton and directed by Henry Selick. It follows
Halloween Town’s Jack Skellington (voiced by Chris Sarandon, sung by Danny Elfman), who discovers Christmas and disastrously tries to take it over before making
amends. Catherine O’Hara voices Sally and Shock; Ken Page voices Oogie Boogie. Made with 227 puppets, the film earned about $76
</item 13>

<item 14>
Tim Burton and Rick Heinrichs developed concept art and storyboards for *The Nightmare Before Christmas*. Disney initially considered a short or TV special, but
shelved it as too strange and fired Burton in 1984. In 1990, Burton and director Henry Selick revived it as a feature film. It earned $50 million in its initial
U.S. run and $8.7 million in a 2006 reissue. Burton resisted sequels to preserve the film’s integrity, though
</item 14>

<item 15>
The Nightmare Before Christmas
It tells the story of Jack Skellington , a resident from `` Halloween Town '' who stumbles through a portal to `` Christmas Town '' and decides to celebrate the
holiday , with some dastardly and comical consequences . Danny Elfman wrote the songs and score , and provided the singing voice of Jack . The principal voice
cast also includes Chris Sarandon , Catherine O'Hara , William Hickey , Ken Page , Paul Reubens , and Glenn Shadix . The Nightmare Before Christmas originated
in a poem written by Tim Burton in 1982 , while he was working as an animator at Walt Disney Feature Animation . With the success of Vincent in the same year ,
Walt Disney Studios began to consider developing The Nightmare Before Christmas as either a short film or 30 - minute television special . Over the years ,
Burton 's thoughts regularly returned to the project , and in 1990 , he made a development deal with Disney . Production started in July 1991 in San Francisco ;
Disney released the film through its Touchstone Pictures banner because the studio believed the film would be `` too dark and scary for kids '' .
</item 15>

<item 16>
The Nightmare Before Christmas
A trading card game is also available . Jim Edwards contends that `` Tim Burton 's animated movie The Nightmare Before Christmas is really a movie about the
marketing business . The movie 's lead character , Jack Skellington , the chief marketing officer ( CMO ) for a successful company , decides that his success is
boring and he wants the company to have a different business plan . '' Reception ( edit ) Box office ( edit ) Around the release of the film , Disney executive
David Hoberman was quoted , `` I hope Nightmare goes out and makes a fortune . If it does , great . If it does n't , that does n't negate the validity of the
process . The budget was less than any Disney blockbuster so it does n't have to earn Aladdin - sized grosses to satisfy us . '' The film earned $50 million in
the United States on its first theatrical run . and was regarded as a moderate `` sleeper hit '' . The Nightmare Before Christmas made a further $8.7 million in
box office gross in its 2006 reissue .
</item 16>

<item 17>
*The Nightmare Before Christmas* is a 1993 American stop-motion animated musical dark fantasy film, directed by Henry Selick and conceived and produced by Tim
Burton. It follows Halloween Town’s Jack Skellington as he discovers Christmas and attempts to bring it to his world. Featuring music by Danny Elfman and voices
including Chris Sarandon and Catherine O’Hara, the 76-minute film was released October 29, 1993. Its $18 million budget yielded $76.2 million
</item 17>

<item 18>
The Nightmare Before Christmas
`` I think those are some of the most inventive moments in cartoon history , in no way racist , even though he was sometimes a villain . We went with Ken Page ,
who is a black singer , and he had no problem with it '' . Accolades ( edit ) The film was nominated for both the Academy Award for Best Visual Effects and the
Hugo Award for Best Dramatic Presentation . Nightmare won the Saturn Award for Best Fantasy Film , while Elfman won Best Music . Selick and the animators were
also nominated for their work . Elfman was nominated for the Golden Globe Award for Best Original Score . Most recently , the film ranked # 1 on Rotten Tomatoes
' `` Top 25 Best Christmas Movies '' list . The film is recognized by American Film Institute in these lists : 2008 : AFI 's 10 Top 10 : Nominated Animation
Film Possible sequel ( edit ) In 2001 , Disney began to consider producing a sequel , but rather than using stop motion , Disney wanted to use computer
animation . Burton convinced Disney to drop the idea .
</item 18>

<item 19>
The Nightmare Before Christmas
This dazzling mix of fun and fright also explodes the notion that animation is kid stuff. ... It 's 74 minutes of timeless movie magic . '' James Berardinelli
stated `` The Nightmare Before Christmas has something to offer just about everyone . For the kids , it 's a fantasy celebrating two holidays . For the adults ,
it 's an opportunity to experience some light entertainment while marveling at how adept Hollywood has become at these techniques . There are songs , laughs ,
and a little romance . In short , The Nightmare Before Christmas does what it intends to : entertain . '' Desson Thomson of The Washington Post enjoyed
stylistic features in common with Oscar Wilde , German Expressionism , the Brothers Grimm and The Cabinet of Dr. Caligari . Michael A. Morrison discusses the
influence of Dr. Seuss ' How the Grinch Stole Christmas ! on the film , writing that Jack parallels the Grinch and Zero parallels Max , the Grinch 's dog .
Philip Nel writes that the film `` challenges the wisdom of adults through its trickster characters '' , contrasting Jack as a `` good trickster '' with Oogie
Boogie , whom he also compares with Dr.
</item 19>

<item 20>
The Nightmare Before Christmas
of the King ( 2003 ) Spider - Man 2 ( 2004 ) Batman Begins ( 2005 ) Superman Returns ( 2006 ) Enchanted ( 2007 ) The Curious Case of Benjamin Button ( 2008 )
Watchmen ( 2009 ) Alice in Wonderland ( 2010 ) Harry Potter and the Deathly Hallows -- Part 2 ( 2011 ) Life of Pi ( 2012 ) Her ( 2013 ) The Hobbit : The Battle
of the Five Armies ( 2014 ) Cinderella ( 2015 ) The Jungle Book ( 2016 ) Disney Christmas films Theatrical shorts Empty Socks ( 1927 ) Mickey 's Orphans ( 1931
) Santa 's Workshop ( 1932 ) Mickey 's Good Deed ( 1932 ) The Night Before Christmas ( 1933 ) Broken Toys ( 1935 ) Toy Tinkers ( 1949 ) Pluto 's Christmas Tree
( 1952 ) The Small One ( 1978 ) Mickey 's Christmas Carol ( 1983 ) The Little Matchgirl ( 2006 ) Olaf 's Frozen Adventure ( 2017 ) Theatrical
</item 20>
=== END ITEM id=7a9325a6677ef2c3 ===
